"""The high-level pipeline: :class:`SlideProcessor` and :class:`TileSelection`.

:class:`SlideProcessor` is the single object users interact with. It owns one open
:class:`SlideReader` (so a slide is opened once and reused) and exposes the three
stages both independently and as a fused :meth:`process` convenience:

    processor = SlideProcessor("slide.svs")
    tiles = processor.select_tiles(qc=[BrightnessQC()])   # stage 1
    detections = processor.detect_cells(tiles, detector)  # stage 2
    cells = processor.extract_cells(detections, output_dir="cells/")  # stage 3

Efficiency choices:

* With no pixel-level QC, :meth:`select_tiles` reads **no** full-resolution tiles —
  it only needs the thumbnail for tissue detection.
* :meth:`process` streams each candidate tile **once**, running QC and detection in
  the same pass (no double reads), mirroring the reference pipeline.
* :meth:`select_tiles` can optionally cache accepted-tile pixels so a later
  :meth:`detect_cells` reuses them instead of re-reading.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ._version import __version__
from .celltable import CellTable
from .config import CropConfig, ExecutionConfig, TilingConfig
from .detection.base import Detection, Detector
from .detections import Detections, DetectionsBuilder
from .exceptions import SlideReadError
from .extraction import extract_cells as _extract_cells
from .extraction import sample_indices
from .geometry import SlideGeometry, Tile
from .io.base import SlideReader, Thumbnail
from .io.factory import open_slide
from .logging_utils import get_logger
from .qc.base import QualityCheck, TileQCResult
from .qc.composite import apply_qc
from .qc.filters import BlurQC, _to_gray
from .qc.tissue import OtsuTissueDetector, TissueDetector, tile_tissue_fraction
from .tiling import build_tile_grid, iter_tile_batches, qc_view
from .visualization import render_detection_overlay, render_qc_overlay, save_image

if TYPE_CHECKING:
    from .roi import ROIMap, SmearROISelector

_log = get_logger("processor")


def _clinical_stop(processed, floor: float, target: int, iou_thresh: float) -> int | None:
    """Index of the first tile at which sharp tiles hold ``target`` cells after dedup.

    Overlapping tiles detect border cells twice; counting raw detections would stop
    short of the target once the final deduplication removes those duplicates.
    """
    from .dedup import deduplicate

    boxes: list[np.ndarray] = []
    confs: list[float] = []
    raw = 0
    for i, (tile, dets, sharp) in enumerate(processed):
        if sharp < floor:
            continue
        for d in dets:
            boxes.append(tile.local_bbox_to_global(np.asarray(d.bbox, dtype=np.float64)))
            confs.append(d.confidence)
        raw += len(dets)
        if raw >= target and len(
            deduplicate(np.asarray(boxes), np.asarray(confs), iou_thresh=iou_thresh)
        ) >= target:
            return i
    return None

# Sentinel so callers can pass tissue=None to disable detection explicitly, while
# the default ("auto") still runs the built-in tissue detector.
_AUTO = "auto"


@dataclass
class RejectedTile:
    """A tile that did not reach detection, and why."""

    tile: Tile
    stage: str  # "tissue" or "qc"
    method: str | None = None
    qc: TileQCResult | None = None


@dataclass
class TileSelection:
    """Result of stage 1: which tiles passed, plus the artefacts to inspect it."""

    accepted: list[Tile]
    rejected: list[RejectedTile]
    thumbnail: Thumbnail
    geometry: SlideGeometry
    tiling: TilingConfig
    tissue_mask: np.ndarray | None = None
    qc_results: dict[int, TileQCResult] = field(default_factory=dict)
    _cache: dict[int, np.ndarray] | None = field(default=None, repr=False)

    def __len__(self) -> int:
        return len(self.accepted)

    @property
    def n_total(self) -> int:
        return len(self.accepted) + len(self.rejected)

    def rejection_summary(self) -> dict[str, int]:
        """Count rejected tiles grouped by the stage/method that rejected them."""
        summary: dict[str, int] = {}
        for r in self.rejected:
            key = r.method or r.stage
            summary[key] = summary.get(key, 0) + 1
        return summary

    def overlay(self, *, color_by_method: bool = False) -> np.ndarray:
        """Render the accepted (blue) / rejected (red) decision on the thumbnail."""
        tiles = list(self.accepted) + [r.tile for r in self.rejected]
        passed = [True] * len(self.accepted) + [False] * len(self.rejected)
        methods = [None] * len(self.accepted) + [
            (r.method or r.stage) for r in self.rejected
        ]
        return render_qc_overlay(
            self.thumbnail, tiles, passed, methods, color_by_method=color_by_method
        )

    def save_overlay(self, path: str | Path, *, color_by_method: bool = False) -> Path:
        return save_image(self.overlay(color_by_method=color_by_method), path)


@dataclass
class ProcessResult:
    """Everything produced by :meth:`SlideProcessor.process`."""

    selection: TileSelection
    detections: Detections
    cells: CellTable
    detections_path: Path | None = None
    roi: ROIMap | None = None


class SlideProcessor:
    """Convert one whole-slide image into quality-controlled single-cell crops."""

    def __init__(
        self,
        slide: str | Path | SlideReader,
        *,
        tiling: TilingConfig | None = None,
        execution: ExecutionConfig | None = None,
        slide_id: str | None = None,
    ) -> None:
        self.reader: SlideReader = slide if isinstance(slide, SlideReader) else open_slide(slide)
        if slide_id is not None:
            self.reader.slide_id = slide_id
        self.tiling = tiling or TilingConfig()
        self.execution = execution or ExecutionConfig()
        self._thumbnail_cache: dict[int, Thumbnail] = {}

    # -- basic accessors ------------------------------------------------------
    @property
    def geometry(self) -> SlideGeometry:
        return self.reader.geometry

    @property
    def slide_id(self) -> str:
        return self.reader.slide_id

    def get_thumbnail(self, max_size: int = 2048) -> Thumbnail:
        """Return (and cache) a slide thumbnail with the given longest side."""
        if max_size not in self._thumbnail_cache:
            self._thumbnail_cache[max_size] = self.reader.thumbnail(max_size)
        return self._thumbnail_cache[max_size]

    # -- stage 1: tile selection ---------------------------------------------
    def select_tiles(
        self,
        qc: Sequence[QualityCheck] | None = None,
        *,
        tissue: TissueDetector | None | str = _AUTO,
        tissue_min_fraction: float = 0.05,
        tiling: TilingConfig | None = None,
        thumb_size: int = 2048,
        entire_slide: bool = False,
        cache_tiles: bool = False,
    ) -> TileSelection:
        """Select tiles to process (stage 1).

        Parameters
        ----------
        qc:
            Ordered list of per-tile :class:`QualityCheck` objects (applied with
            short-circuiting). ``None``/empty means no pixel-level QC.
        tissue:
            Thumbnail-level pre-filter. ``"auto"`` (default) uses the built-in
            :class:`OtsuTissueDetector`; pass a detector to customise, or ``None`` to
            disable. Ignored when ``entire_slide`` is True.
        tissue_min_fraction:
            Minimum tissue coverage of a tile's footprint to keep it.
        entire_slide:
            Process every grid tile (skip tissue detection) — the "whole slide"
            escape hatch when no QC is given.
        cache_tiles:
            Keep accepted-tile pixels in memory so a later :meth:`detect_cells` can
            reuse them without re-reading. Ignored when QC runs at a different
            resolution than detection (the cached pixels would be the coarse QC view,
            not what the detector needs).
        """
        tiling = tiling or self.tiling
        qc = list(qc or [])
        thumbnail = self.get_thumbnail(thumb_size)
        grid = build_tile_grid(self.geometry, tiling)

        candidates, tissue_rejected, tissue_mask = self._apply_tissue(
            grid, thumbnail, tissue, tissue_min_fraction, entire_slide
        )
        _log.info(
            "%s: grid=%d tissue-kept=%d", self.slide_id, len(grid), len(candidates)
        )

        rejected: list[RejectedTile] = list(tissue_rejected)
        qc_results: dict[int, TileQCResult] = {}
        cache: dict[int, np.ndarray] | None = None

        if not qc:
            # No pixel QC: no full-resolution tiles are read in this stage at all.
            accepted = list(candidates)
        else:
            det_level, _ = self._resolve_detection(tiling)
            qc_level, qc_ds = self._resolve_qc(tiling)
            qc_differs = qc_level != det_level
            if qc_differs:
                _log.info(
                    "%s: QC reads at level %d (downsample %.3g), detection at level %d",
                    self.slide_id, qc_level, qc_ds, det_level,
                )
                read_tiles = [qc_view(t, qc_level, qc_ds) for t in candidates]
            else:
                read_tiles = candidates
            index_to_tile = {t.index: t for t in candidates}

            accepted = []
            # Caching only makes sense when QC read the detection-resolution pixels.
            cache = {} if (cache_tiles and not qc_differs) else None
            for batch_tiles, batch_imgs in iter_tile_batches(
                self.reader, read_tiles, self.execution
            ):
                results = apply_qc(qc, batch_imgs)
                for read_tile, img, res in zip(batch_tiles, batch_imgs, results, strict=True):
                    tile = index_to_tile[read_tile.index]  # the detection-level tile
                    qc_results[tile.index] = res
                    if res.passed:
                        accepted.append(tile)
                        if cache is not None:
                            cache[tile.index] = img
                    else:
                        method = res.failed_methods[0] if res.failed_methods else "qc"
                        rejected.append(
                            RejectedTile(tile=tile, stage="qc", method=method, qc=res)
                        )

        return TileSelection(
            accepted=accepted,
            rejected=rejected,
            thumbnail=thumbnail,
            geometry=self.geometry,
            tiling=tiling,
            tissue_mask=tissue_mask,
            qc_results=qc_results,
            _cache=cache,
        )

    def _apply_tissue(self, grid, thumbnail, tissue, min_fraction, entire_slide):
        if entire_slide or tissue is None:
            return grid, [], None
        detector = tissue
        if tissue == _AUTO:
            detector = OtsuTissueDetector()
        try:
            mask = detector.detect(thumbnail.image)
        except Exception as exc:  # noqa: BLE001
            if tissue == _AUTO:
                _log.warning(
                    "tissue detection unavailable (%s); processing entire slide", exc
                )
                return grid, [], None
            raise
        kept, rejected = [], []
        for tile in grid:
            frac = tile_tissue_fraction(mask, tile, thumbnail.scale_x, thumbnail.scale_y)
            if frac >= min_fraction:
                kept.append(tile)
            else:
                rejected.append(RejectedTile(tile=tile, stage="tissue", method="tissue"))
        return kept, rejected, mask

    # -- stage 2: detection ---------------------------------------------------
    def detect_cells(
        self,
        tiles: TileSelection | Sequence[Tile],
        detector: Detector,
        *,
        tiling: TilingConfig | None = None,
        qc_descriptions: list | None = None,
        tissue_description: dict | None = None,
    ) -> Detections:
        """Run ``detector`` over the selected tiles and return global :class:`Detections`."""
        selection = tiles if isinstance(tiles, TileSelection) else None
        tile_list = list(selection.accepted) if selection is not None else list(tiles)
        tiling = tiling or (selection.tiling if selection is not None else self.tiling)

        builder = DetectionsBuilder()
        cache = selection._cache if selection is not None else None

        if cache is not None and all(t.index in cache for t in tile_list):
            _log.debug("detect_cells: reusing %d cached tiles", len(tile_list))
            for start in range(0, len(tile_list), self.execution.batch_size):
                batch = tile_list[start : start + self.execution.batch_size]
                imgs = [cache[t.index] for t in batch]
                for tile, dets in zip(batch, detector.detect_batch(imgs), strict=True):
                    builder.add(tile, dets)
        else:
            for batch_tiles, batch_imgs in iter_tile_batches(
                self.reader, tile_list, self.execution
            ):
                for tile, dets in zip(
                    batch_tiles, detector.detect_batch(batch_imgs), strict=True
                ):
                    builder.add(tile, dets)

        metadata = self._build_metadata(
            tiling, detector, qc_descriptions, tissue_description
        )
        detections = builder.build(metadata)
        _log.info("%s: %d detections", self.slide_id, len(detections))
        return detections

    # -- stage 3: extraction --------------------------------------------------
    def extract_cells(
        self,
        detections: Detections,
        *,
        output_dir: str | Path,
        crop: CropConfig | None = None,
        crop_size: int | None = None,
        crop_size_um: float | None = None,
        output_size: int | None = None,
        deduplicate: bool = True,
        dedup_method: str = "grid",
        iou_thresh: float = 0.75,
        min_distance: float | None = None,
        deepest_tile: bool = False,
        max_cells: int = 0,
        ratio: float = 1.0,
        seed: int = 0,
        write_images: bool = True,
        write_metadata: bool = True,
        metadata_format: str = "csv",
        metadata_path: str | Path | None = None,
        skip_existing: bool = False,
    ) -> CellTable:
        """Deduplicate, subsample, crop and write single-cell images + metadata (stage 3).

        ``deepest_tile`` drops the cut copies made by overlapping tiles before NMS (see
        :func:`smear2cell.dedup.deepest_tile_keep`). ``detections.cell_ids`` is set to the
        ``cell_id`` each detection became (``-1`` for duplicates / unsampled ones), linking
        the raw detections to the cell table.
        """
        if crop is None:
            if crop_size is None and crop_size_um is None:
                crop_size = 144
            crop = CropConfig(
                crop_size=crop_size,
                crop_size_um=crop_size_um,
                output_size=output_size,
            )

        keep = np.arange(len(detections))
        if deduplicate and len(detections) > 0:
            keep = detections.dedup_indices(
                deepest_tile=deepest_tile,
                method=dedup_method,
                iou_thresh=iou_thresh,
                min_distance=min_distance,
            )
            _log.info("%s: dedup %d -> %d", self.slide_id, len(detections), keep.size)
        final = detections[keep]

        rng = np.random.default_rng(seed)
        sampled = sample_indices(len(final), max_cells, ratio, rng)
        if sampled.size < len(final):
            _log.info("%s: sampled %d/%d cells", self.slide_id, sampled.size, len(final))

        table = _extract_cells(
            self.reader,
            final,
            output_dir,
            config=crop,
            execution=self.execution,
            indices=sampled,
            slide_id=self.slide_id,
            detector_name=str((final.metadata.get("detector") or {}).get("detector", "")),
            write_images=write_images,
            skip_existing=skip_existing,
        )
        detections.cell_ids[:] = -1
        detections.cell_ids[keep[sampled]] = sampled

        if write_metadata:
            path = (
                Path(metadata_path)
                if metadata_path is not None
                else Path(output_dir) / f"{self.slide_id}_cells.{metadata_format}"
            )
            table.save(path, format=metadata_format)
            _log.info("%s: wrote cell table -> %s", self.slide_id, path)
        return table

    # -- QC visualisation -----------------------------------------------------
    def save_detection_examples(
        self,
        detections: Detections,
        output_dir: str | Path,
        *,
        n_per_group: int = 3,
        draw_masks: bool = True,
        tiles: Sequence[Tile] | None = None,
    ) -> list[Path]:
        """Save example tiles with detection boxes overlaid, for eyeballing quality.

        Detections are grouped by their originating tile and the tiles are ranked by
        detection count; the top ``n_per_group`` (``high_``), middle ``n_per_group``
        (``mid_``) and bottom ``n_per_group`` (``low_``) tiles are re-read from the
        slide, their detections drawn on top, and written as
        ``<group>_<rank>_n<count>_x<x>_y<y>.png`` (mirrors the reference pipeline's
        overlay examples). Returns the written paths.

        Pass the processed ``tiles`` to also save up to ``n_per_group`` tiles in which
        the detector found **nothing** (``zero_``), spread evenly over the list — the
        most direct way to spot cells the detector misses. The tile geometry is
        otherwise reconstructed from the detections' metadata.
        """
        meta = detections.metadata
        tile_size = int(meta.get("tile_size", 512))
        level = int(meta.get("level", 0))
        downsample = float(meta.get("downsample", 1.0))

        # (group, rank, x0, y0, count, detection indices) for every example to write
        examples: list[tuple[str, int, int, int, int, np.ndarray]] = []
        detected: set[tuple[int, int]] = set()
        if len(detections):
            uniq, inv = np.unique(detections.tile_xy, axis=0, return_inverse=True)
            inv = inv.reshape(-1)
            counts = np.bincount(inv, minlength=len(uniq))
            order = np.argsort(counts, kind="stable")  # ascending count
            k = min(n_per_group, len(order))
            mid_start = max(0, len(order) // 2 - k // 2)
            groups = {
                "high": order[::-1][:k],
                "mid": order[mid_start : mid_start + k],
                "low": order[:k],
            }
            seen: set[int] = set()
            for group, tile_indices in groups.items():
                for rank, u in enumerate(tile_indices, 1):
                    u = int(u)
                    if u in seen:  # few tiles -> groups can overlap; keep each tile once
                        continue
                    seen.add(u)
                    examples.append((group, rank, int(uniq[u, 0]), int(uniq[u, 1]),
                                     int(counts[u]), np.nonzero(inv == u)[0]))
            detected = {(int(x), int(y)) for x, y in uniq}
        if tiles:
            empty = [t for t in tiles if (t.x0, t.y0) not in detected]
            if empty and n_per_group > 0:
                pick = np.unique(np.linspace(0, len(empty) - 1, min(n_per_group, len(empty))).round())
                for rank, j in enumerate(pick.astype(int), 1):
                    examples.append(("zero", rank, empty[j].x0, empty[j].y0, 0, np.zeros(0, int)))
        if not examples:
            _log.info("%s: no tiles to sample examples from", self.slide_id)
            return []

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        for idx, (group, rank, x0, y0, count, det_idx) in enumerate(examples):
            tile = Tile(index=idx, x0=x0, y0=y0, width=tile_size, height=tile_size,
                        level=level, downsample=downsample)
            try:
                img = self.reader.read_tile(tile)
            except SlideReadError as exc:
                _log.warning("example tile read failed at (%d,%d): %s", x0, y0, exc)
                continue
            offset = np.array([x0, y0], dtype=np.float64)
            local: list[Detection] = []
            for i in det_idx:
                i = int(i)
                gb = detections.bboxes[i].astype(np.float64)
                lb = (gb - np.array([x0, y0, x0, y0])) / downsample
                mask = None
                if draw_masks and detections.has_masks:
                    poly = detections.polygon(i)
                    if poly.shape[0] >= 3:
                        mask = (poly.astype(np.float64) - offset) / downsample
                local.append(
                    Detection(
                        bbox=(float(lb[0]), float(lb[1]), float(lb[2]), float(lb[3])),
                        confidence=float(detections.confidences[i]),
                        class_id=int(detections.class_ids[i]),
                        mask=mask,
                    )
                )
            path = out_dir / f"{group}_{rank}_n{count}_x{x0}_y{y0}.png"
            save_image(render_detection_overlay(img, local), path)
            written.append(path)
        _log.info("%s: wrote %d detection example patches -> %s", self.slide_id, len(written), out_dir)
        return written

    # -- fused convenience ----------------------------------------------------
    def process(
        self,
        detector: Detector,
        *,
        output_dir: str | Path,
        qc: Sequence[QualityCheck] | None = None,
        tissue: TissueDetector | None | str = _AUTO,
        tissue_min_fraction: float = 0.05,
        tiling: TilingConfig | None = None,
        thumb_size: int = 2048,
        entire_slide: bool = False,
        crop: CropConfig | None = None,
        crop_size: int | None = 144,
        deduplicate: bool = True,
        iou_thresh: float = 0.75,
        deepest_tile: bool = False,
        max_cells: int = 0,
        ratio: float = 1.0,
        seed: int = 0,
        save_detections: bool | str | Path = False,
        save_overlay: bool | str | Path = False,
        roi: SmearROISelector | None = None,
    ) -> ProcessResult:
        """Run the whole pipeline over the slide and return selection + detections + cells.

        With ``roi`` (a :class:`~smear2cell.roi.SmearROISelector`) only the readable
        region of the smear is processed: tiles are ranked by the ROI score and read
        best-first — all of the kept fraction in research mode, until the cell target is
        met in clinical mode — and blurred tiles are dropped at the end. ``tissue`` and
        ``entire_slide`` are then ignored (the ROI map has its own smear mask) and QC runs
        at detection resolution.

        When QC runs at the detection resolution (the default), QC and detection share
        a single read of each candidate tile (no double reads). When QC is configured
        coarser (``TilingConfig.qc_level`` / ``qc_magnification``), QC reads cheap
        downsampled tiles first and only accepted tiles are then read at full
        resolution for detection.
        """
        tiling = tiling or self.tiling
        qc = list(qc or [])
        tissue_desc = self._tissue_description(tissue, entire_slide)

        det_level, _ = self._resolve_detection(tiling)
        qc_level, _ = self._resolve_qc(tiling)
        roi_map = None

        if roi is not None:
            selection, detections, roi_map = self._process_roi(
                detector, roi, qc, tiling, thumb_size, iou_thresh
            )
        elif qc and qc_level != det_level:
            # Two-phase: coarse QC read, then full-resolution detection of survivors.
            selection = self.select_tiles(
                qc=qc,
                tissue=tissue,
                tissue_min_fraction=tissue_min_fraction,
                tiling=tiling,
                thumb_size=thumb_size,
                entire_slide=entire_slide,
            )
            detections = self.detect_cells(
                selection,
                detector,
                tiling=tiling,
                qc_descriptions=[c.describe() for c in qc],
                tissue_description=tissue_desc,
            )
        else:
            # Fused single pass: QC and detection share one read of each tile.
            thumbnail = self.get_thumbnail(thumb_size)
            grid = build_tile_grid(self.geometry, tiling)
            candidates, tissue_rejected, tissue_mask = self._apply_tissue(
                grid, thumbnail, tissue, tissue_min_fraction, entire_slide
            )
            rejected: list[RejectedTile] = list(tissue_rejected)
            accepted: list[Tile] = []
            qc_results: dict[int, TileQCResult] = {}
            builder = DetectionsBuilder()

            for batch_tiles, batch_imgs in iter_tile_batches(
                self.reader, candidates, self.execution
            ):
                if qc:
                    results = apply_qc(qc, batch_imgs)
                    keep_idx = []
                    for k, res in enumerate(results):
                        qc_results[batch_tiles[k].index] = res
                        if res.passed:
                            keep_idx.append(k)
                        else:
                            method = res.failed_methods[0] if res.failed_methods else "qc"
                            rejected.append(
                                RejectedTile(
                                    tile=batch_tiles[k], stage="qc", method=method, qc=res
                                )
                            )
                else:
                    keep_idx = list(range(len(batch_tiles)))

                kept_tiles = [batch_tiles[k] for k in keep_idx]
                kept_imgs = [batch_imgs[k] for k in keep_idx]
                accepted.extend(kept_tiles)
                for tile, dets in zip(
                    kept_tiles, detector.detect_batch(kept_imgs), strict=True
                ):
                    builder.add(tile, dets)

            selection = TileSelection(
                accepted=accepted,
                rejected=rejected,
                thumbnail=thumbnail,
                geometry=self.geometry,
                tiling=tiling,
                tissue_mask=tissue_mask,
                qc_results=qc_results,
            )
            metadata = self._build_metadata(
                tiling, detector, [c.describe() for c in qc], tissue_desc
            )
            detections = builder.build(metadata)

        _log.info(
            "%s: process -> %d accepted tiles, %d detections",
            self.slide_id,
            len(selection),
            len(detections),
        )

        if save_overlay:
            ov_path = (
                Path(save_overlay)
                if not isinstance(save_overlay, bool)
                else Path(output_dir) / f"{self.slide_id}_qc_overlay.png"
            )
            selection.save_overlay(ov_path)

        cells = self.extract_cells(
            detections,
            output_dir=output_dir,
            crop=crop,
            crop_size=crop_size,
            deduplicate=deduplicate,
            iou_thresh=iou_thresh,
            deepest_tile=deepest_tile,
            max_cells=max_cells,
            ratio=ratio,
            seed=seed,
        )
        # Saved after extraction so the file records which detections became cells.
        det_path = None
        if save_detections:
            det_path = (
                Path(save_detections)
                if not isinstance(save_detections, bool)
                else Path(output_dir) / f"{self.slide_id}.h5"
            )
            detections.save(det_path)
        return ProcessResult(
            selection=selection,
            detections=detections,
            cells=cells,
            detections_path=det_path,
            roi=roi_map,
        )

    def _process_roi(self, detector, roi, qc, tiling, thumb_size, iou_thresh=0.75):
        """Best-first processing of the smear region chosen by ``roi`` (see ``process``)."""
        thumbnail = self.get_thumbnail(thumb_size)
        grid = build_tile_grid(self.geometry, tiling)
        _, downsample = self._resolve_detection(tiling)
        cell = max(1, int(round(tiling.stride * downsample)))
        roi_map = roi.build_map(self.reader, cell, thumbnail)
        todo, dropped = roi_map.select(grid)
        rejected = [RejectedTile(tile=t, stage="roi", method="roi") for t in dropped]
        clinical = roi.mode == "clinical"
        target = roi.target
        _log.info(
            "%s: ROI %s mode -> %d of %d grid tiles queued%s", self.slide_id, roi.mode,
            len(todo), len(grid), f" (target {target} cells)" if clinical else "",
        )

        processed: list[tuple[Tile, list, float]] = []
        qc_results: dict[int, TileQCResult] = {}
        n_read = 0
        for batch_tiles, batch_imgs in iter_tile_batches(self.reader, todo, self.execution):
            n_read += len(batch_tiles)
            keep = list(range(len(batch_tiles)))
            if qc:
                keep = []
                for k, res in enumerate(apply_qc(qc, batch_imgs)):
                    qc_results[batch_tiles[k].index] = res
                    if res.passed:
                        keep.append(k)
                    else:
                        method = res.failed_methods[0] if res.failed_methods else "qc"
                        rejected.append(RejectedTile(batch_tiles[k], "qc", method, res))
            imgs = [batch_imgs[k] for k in keep]
            for k, dets in zip(keep, detector.detect_batch(imgs), strict=True):
                sharp = BlurQC._laplacian_variance(_to_gray(batch_imgs[k]))
                processed.append((batch_tiles[k], dets, sharp))
            if clinical and processed:
                # stop at the first tile where the sharp tiles' *unique* cells reach the
                # target; whole tiles only, so the target is met or passed by < 1 tile
                floor = roi.blur_rel * float(np.median([p[2] for p in processed]))
                stop = _clinical_stop(processed, floor, target, iou_thresh)
                if stop is not None:
                    del processed[stop + 1:]
                    break
        # everything queued but not used (never read, or trimmed after the target) is unused
        seen = {p[0].index for p in processed} | {r.tile.index for r in rejected}
        rejected.extend(RejectedTile(tile=t, stage="roi", method="roi")
                        for t in todo if t.index not in seen)

        floor = roi.blur_rel * float(np.median([p[2] for p in processed])) if processed else 0.0
        builder = DetectionsBuilder()
        accepted: list[Tile] = []
        for tile, dets, sharp in processed:
            if sharp < floor:
                rejected.append(RejectedTile(tile=tile, stage="blur", method="blur"))
                continue
            accepted.append(tile)
            builder.add(tile, dets)
        n_blur = len(processed) - len(accepted)
        _log.info(
            "%s: ROI read %d tiles, kept %d (%d blurred), %d detections", self.slide_id,
            n_read, len(accepted), n_blur, len(builder),
        )
        roi_map.info.update(n_queued=len(todo), n_read=n_read, n_blurred=n_blur,
                            sharpness_floor=floor)
        selection = TileSelection(
            accepted=accepted, rejected=rejected, thumbnail=thumbnail, geometry=self.geometry,
            tiling=tiling, tissue_mask=None, qc_results=qc_results,
        )
        metadata = self._build_metadata(tiling, detector, [c.describe() for c in qc], None)
        metadata["roi"] = {**roi.describe(), **roi_map.info}
        return selection, builder.build(metadata), roi_map

    # -- helpers --------------------------------------------------------------
    def _resolve_detection(self, tiling: TilingConfig) -> tuple[int, float]:
        """(level, downsample) at which tiles are read for detection."""
        return self.geometry.resolve_level(tiling.level, tiling.magnification)

    def _resolve_qc(self, tiling: TilingConfig) -> tuple[int, float]:
        """(level, downsample) at which tiles are read for QC (may be coarser)."""
        if tiling.has_qc_override:
            return self.geometry.resolve_level(tiling.qc_level, tiling.qc_magnification)
        return self._resolve_detection(tiling)

    def _tissue_description(self, tissue, entire_slide) -> dict | None:
        if entire_slide or tissue is None:
            return None
        det = OtsuTissueDetector() if tissue == _AUTO else tissue
        return det.describe()

    def _build_metadata(self, tiling, detector, qc_descriptions, tissue_description) -> dict:
        g = self.geometry
        level, downsample = self._resolve_detection(tiling)
        qc_level, qc_downsample = self._resolve_qc(tiling)
        return {
            "slide_id": self.slide_id,
            "slide_path": str(getattr(self.reader, "path", "")),
            "slide_width": g.width,
            "slide_height": g.height,
            "mpp": g.mpp,
            "objective_power": g.objective_power,
            "tile_size": tiling.tile_size,
            "overlap": tiling.overlap,
            "level": level,
            "downsample": downsample,
            "magnification": tiling.magnification,
            "qc_level": qc_level,
            "qc_downsample": qc_downsample,
            "detector": detector.describe() if detector is not None else None,
            "qc": qc_descriptions or [],
            "tissue": tissue_description,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "smear2cell_version": __version__,
        }

    # -- lifecycle ------------------------------------------------------------
    def close(self) -> None:
        self.reader.close()

    def __enter__(self) -> SlideProcessor:
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False

    def __repr__(self) -> str:
        return f"SlideProcessor(slide_id={self.slide_id!r}, {self.reader!r})"
