"""The :class:`Detections` container and its HDF5 serialisation.

:class:`Detections` is the pipeline's reusable intermediate artifact. It stores every
detection for a slide in **global level-0 coordinates** using a compact struct-of-
arrays layout (parallel numpy arrays, not one object per cell) so it scales to
millions of detections. Optional segmentation polygons are stored ragged (a single
concatenated coordinate array plus per-detection offsets), and so are the binary masks
of a segmentation model (bit-packed, each cropped to its box, full size even when the
cell is larger than its crop). ``cell_ids`` links each detection to the cell table: the
``cell_id`` of the crop it became, or ``-1`` for a duplicate / unsampled detection.

Persisted to HDF5 so that detection — the expensive GPU stage — need only run once;
deduplication and cropping parameters can then be explored by reloading::

    detections.save("slide.h5")
    detections = Detections.load("slide.h5")   # standalone, no SlideProcessor needed
    cells = processor.extract_cells(detections, crop_size=144)

The file also carries enough metadata (slide geometry, tiling params, detector/QC
descriptions, package version) to reproduce and inspect the run.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ._version import __version__
from .detection.base import Detection
from .geometry import Tile

_GZIP = {"compression": "gzip"}


@dataclass
class Detections:
    """A slide's detections in global level-0 coordinates (struct of arrays)."""

    centers: np.ndarray  # (N, 2) float32
    bboxes: np.ndarray  # (N, 4) float32  x1,y1,x2,y2
    confidences: np.ndarray  # (N,) float32
    class_ids: np.ndarray  # (N,) int32
    tile_xy: np.ndarray  # (N, 2) int32   originating tile origin (level-0)
    poly_coords: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.float32))
    poly_offsets: np.ndarray = field(default_factory=lambda: np.zeros((1,), np.int64))
    # Binary masks: packed bits of each (h, w) raster, its offset into mask_bits, and
    # mask_rects = (x0, y0, h, w) — level-0 origin + raster size in read-level pixels
    # (metadata["downsample"] level-0 px each).
    mask_bits: np.ndarray = field(default_factory=lambda: np.zeros((0,), np.uint8))
    mask_offsets: np.ndarray = field(default_factory=lambda: np.zeros((1,), np.int64))
    mask_rects: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.int32))
    cell_ids: np.ndarray | None = None  # (N,) int64, -1 = not a cell
    class_names: dict[int, str] = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.centers = np.asarray(self.centers, dtype=np.float32).reshape(-1, 2)
        self.bboxes = np.asarray(self.bboxes, dtype=np.float32).reshape(-1, 4)
        self.confidences = np.asarray(self.confidences, dtype=np.float32).reshape(-1)
        self.class_ids = np.asarray(self.class_ids, dtype=np.int32).reshape(-1)
        self.tile_xy = np.asarray(self.tile_xy, dtype=np.int32).reshape(-1, 2)
        self.poly_coords = np.asarray(self.poly_coords, dtype=np.float32).reshape(-1, 2)
        self.poly_offsets = np.asarray(self.poly_offsets, dtype=np.int64).reshape(-1)
        n = self.centers.shape[0]
        if not (
            self.bboxes.shape[0]
            == self.confidences.shape[0]
            == self.class_ids.shape[0]
            == self.tile_xy.shape[0]
            == n
        ):
            raise ValueError("Detections arrays have mismatched lengths.")
        # With no polygon coordinates every detection has an empty mask, so the
        # offsets are all-zero of length n+1 regardless of what was passed in.
        if self.poly_coords.shape[0] == 0:
            self.poly_offsets = np.zeros((n + 1,), dtype=np.int64)
        elif self.poly_offsets.shape[0] != n + 1:
            raise ValueError("poly_offsets must have length n + 1 when masks are present.")
        self.mask_bits = np.asarray(self.mask_bits, dtype=np.uint8).reshape(-1)
        if self.mask_bits.shape[0] == 0:
            self.mask_offsets = np.zeros((n + 1,), dtype=np.int64)
            self.mask_rects = np.zeros((n, 4), dtype=np.int32)
        else:
            self.mask_offsets = np.asarray(self.mask_offsets, dtype=np.int64).reshape(-1)
            self.mask_rects = np.asarray(self.mask_rects, dtype=np.int32).reshape(-1, 4)
            if self.mask_offsets.shape[0] != n + 1 or self.mask_rects.shape[0] != n:
                raise ValueError("mask_offsets / mask_rects must match the detections.")
        if self.cell_ids is None:
            self.cell_ids = np.full((n,), -1, dtype=np.int64)
        self.cell_ids = np.asarray(self.cell_ids, dtype=np.int64).reshape(-1)
        if self.cell_ids.shape[0] != n:
            raise ValueError("cell_ids must have one entry per detection.")

    # -- basics ---------------------------------------------------------------
    def __len__(self) -> int:
        return self.centers.shape[0]

    @property
    def n(self) -> int:
        return len(self)

    @property
    def has_masks(self) -> bool:
        return self.poly_coords.shape[0] > 0

    def polygon(self, i: int) -> np.ndarray:
        """Return detection ``i``'s ``(K, 2)`` polygon (empty if it has no mask)."""
        s, e = int(self.poly_offsets[i]), int(self.poly_offsets[i + 1])
        return self.poly_coords[s:e]

    @property
    def has_bitmasks(self) -> bool:
        return self.mask_bits.shape[0] > 0

    def bitmask(self, i: int) -> tuple[np.ndarray, tuple[int, int]]:
        """Return detection ``i``'s ``(h, w)`` bool mask and its level-0 ``(x0, y0)``.

        The raster is at the read level (``metadata["downsample"]`` level-0 px per
        pixel); it is empty (``(0, 0)``) when the detection has no mask.
        """
        x0, y0, h, w = (int(v) for v in self.mask_rects[i])
        s, e = int(self.mask_offsets[i]), int(self.mask_offsets[i + 1])
        bits = np.unpackbits(self.mask_bits[s:e], count=h * w)
        return bits.reshape(h, w).astype(bool), (x0, y0)

    def class_name(self, i: int) -> str:
        return self.class_names.get(int(self.class_ids[i]), str(int(self.class_ids[i])))

    # -- subsetting -----------------------------------------------------------
    def __getitem__(self, index) -> Detections:
        idx = self._normalise_index(index)
        return self._subset(idx)

    def _normalise_index(self, index) -> np.ndarray:
        if isinstance(index, slice):
            return np.arange(len(self))[index]
        arr = np.asarray(index)
        if arr.dtype == bool:
            if arr.shape[0] != len(self):
                raise IndexError("boolean mask length mismatch.")
            return np.nonzero(arr)[0]
        return arr.astype(np.int64).reshape(-1)

    def _subset(self, idx: np.ndarray) -> Detections:
        new_polys: list[np.ndarray] = []
        new_offsets = np.empty(idx.shape[0] + 1, dtype=np.int64)
        new_offsets[0] = 0
        for k, i in enumerate(idx):
            s, e = int(self.poly_offsets[i]), int(self.poly_offsets[i + 1])
            if e > s:
                new_polys.append(self.poly_coords[s:e])
            new_offsets[k + 1] = new_offsets[k] + (e - s)
        poly_coords = (
            np.concatenate(new_polys, axis=0) if new_polys else np.zeros((0, 2), np.float32)
        )
        starts, ends = self.mask_offsets[idx], self.mask_offsets[idx + 1]
        mask_offsets = np.concatenate([[0], np.cumsum(ends - starts)]).astype(np.int64)
        mask_bits = (
            np.concatenate([self.mask_bits[s:e] for s, e in zip(starts, ends, strict=True)])
            if self.has_bitmasks and idx.size
            else np.zeros((0,), np.uint8)
        )
        return Detections(
            centers=self.centers[idx],
            bboxes=self.bboxes[idx],
            confidences=self.confidences[idx],
            class_ids=self.class_ids[idx],
            tile_xy=self.tile_xy[idx],
            poly_coords=poly_coords,
            poly_offsets=new_offsets,
            mask_bits=mask_bits,
            mask_offsets=mask_offsets,
            mask_rects=self.mask_rects[idx],
            cell_ids=self.cell_ids[idx],
            class_names=dict(self.class_names),
            metadata=dict(self.metadata),
        )

    def filter(self, mask: Sequence[bool] | np.ndarray) -> Detections:
        """Return the subset selected by a boolean mask or index array."""
        return self[mask]

    def dedup_indices(self, *, deepest_tile: bool = False, **kwargs) -> np.ndarray:
        """Indices of the detections that survive deduplication.

        With ``deepest_tile`` each cell seen by several overlapping tiles is first kept
        only from the tile it sits deepest in (see :func:`smear2cell.dedup.deepest_tile_keep`);
        ``kwargs`` then go to :func:`smear2cell.dedup.deduplicate`.
        """
        from .dedup import deduplicate, deepest_tile_keep

        idx = np.arange(len(self))
        if deepest_tile and len(self):
            md = self.metadata
            footprint = float(md["tile_size"]) * float(md.get("downsample", 1.0))
            idx = np.nonzero(
                deepest_tile_keep(
                    self.bboxes, self.centers, self.tile_xy, footprint,
                    (md.get("slide_width"), md.get("slide_height")),
                )
            )[0]
        keep = deduplicate(self.bboxes[idx], self.confidences[idx], **kwargs)
        return idx[keep]

    def deduplicate(self, **kwargs) -> Detections:
        """Deduplicate overlapping detections; see :meth:`dedup_indices`."""
        result = self[self.dedup_indices(**kwargs)]
        result.metadata = {**self.metadata, "deduplicated": True, "dedup_kwargs": _jsonable(kwargs)}
        return result

    # -- iteration / export ---------------------------------------------------
    def to_records(self, slide_id: str | None = None) -> Iterator[dict]:
        """Yield one flat dict per detection (handy for CSV/DataFrame export)."""
        slide_id = slide_id or self.metadata.get("slide_id", "slide")
        for i in range(len(self)):
            x1, y1, x2, y2 = (float(v) for v in self.bboxes[i])
            yield {
                "slide_id": slide_id,
                "x": float(self.centers[i, 0]),
                "y": float(self.centers[i, 1]),
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "width": x2 - x1,
                "height": y2 - y1,
                "confidence": float(self.confidences[i]),
                "class_id": int(self.class_ids[i]),
                "class": self.class_name(i),
                "tile_x": int(self.tile_xy[i, 0]),
                "tile_y": int(self.tile_xy[i, 1]),
            }

    # -- combining ------------------------------------------------------------
    @classmethod
    def concat(cls, parts: Sequence[Detections]) -> Detections:
        parts = [p for p in parts if len(p) > 0]
        if not parts:
            return cls.empty()
        class_names: dict[int, str] = {}
        for p in parts:
            class_names.update(p.class_names)
        # Shift each part's polygon offsets so the concatenated offset array is monotone.
        all_polys, all_offsets = [], [np.array([0], dtype=np.int64)]
        running = 0
        for p in parts:
            all_polys.append(p.poly_coords)
            all_offsets.append(p.poly_offsets[1:] + running)
            running += p.poly_coords.shape[0]
        bit_offsets, running = [np.array([0], dtype=np.int64)], 0
        for p in parts:
            bit_offsets.append(p.mask_offsets[1:] + running)
            running += p.mask_bits.shape[0]
        return cls(
            centers=np.concatenate([p.centers for p in parts]),
            bboxes=np.concatenate([p.bboxes for p in parts]),
            confidences=np.concatenate([p.confidences for p in parts]),
            class_ids=np.concatenate([p.class_ids for p in parts]),
            tile_xy=np.concatenate([p.tile_xy for p in parts]),
            poly_coords=np.concatenate(all_polys) if all_polys else np.zeros((0, 2), np.float32),
            poly_offsets=np.concatenate(all_offsets),
            mask_bits=np.concatenate([p.mask_bits for p in parts]),
            mask_offsets=np.concatenate(bit_offsets),
            mask_rects=np.concatenate([p.mask_rects for p in parts]),
            cell_ids=np.concatenate([p.cell_ids for p in parts]),
            class_names=class_names,
            metadata=dict(parts[0].metadata),
        )

    @classmethod
    def empty(cls, metadata: dict | None = None) -> Detections:
        return cls(
            centers=np.zeros((0, 2), np.float32),
            bboxes=np.zeros((0, 4), np.float32),
            confidences=np.zeros((0,), np.float32),
            class_ids=np.zeros((0,), np.int32),
            tile_xy=np.zeros((0, 2), np.int32),
            poly_coords=np.zeros((0, 2), np.float32),
            poly_offsets=np.zeros((1,), np.int64),
            metadata=metadata or {},
        )

    # -- persistence ----------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        """Write the detections to an HDF5 file and return its path."""
        import h5py

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as f:
            g = f.create_group("detections")
            g.create_dataset("centers", data=self.centers, **_GZIP)
            g.create_dataset("bboxes", data=self.bboxes, **_GZIP)
            g.create_dataset("confidences", data=self.confidences, **_GZIP)
            g.create_dataset("class_ids", data=self.class_ids, **_GZIP)
            g.create_dataset("tile_xy", data=self.tile_xy, **_GZIP)
            g.create_dataset("poly_coords", data=self.poly_coords, **_GZIP)
            g.create_dataset("poly_offsets", data=self.poly_offsets, **_GZIP)
            g.create_dataset("mask_bits", data=self.mask_bits, **_GZIP)
            g.create_dataset("mask_offsets", data=self.mask_offsets, **_GZIP)
            g.create_dataset("mask_rects", data=self.mask_rects, **_GZIP)
            g.create_dataset("cell_ids", data=self.cell_ids, **_GZIP)
            f.attrs["smear2cell_version"] = __version__
            f.attrs["n_detections"] = len(self)
            f.attrs["class_names"] = json.dumps({int(k): v for k, v in self.class_names.items()})
            f.attrs["metadata"] = json.dumps(_jsonable(self.metadata))
        return path

    @classmethod
    def load(cls, path: str | Path) -> Detections:
        """Load detections previously written by :meth:`save`."""
        import h5py

        with h5py.File(Path(path), "r") as f:
            g = f["detections"]
            class_names = {
                int(k): v for k, v in json.loads(f.attrs.get("class_names", "{}")).items()
            }
            metadata = json.loads(f.attrs.get("metadata", "{}"))
            return cls(
                centers=g["centers"][:],
                bboxes=g["bboxes"][:],
                confidences=g["confidences"][:],
                class_ids=g["class_ids"][:],
                tile_xy=g["tile_xy"][:],
                poly_coords=g["poly_coords"][:],
                poly_offsets=g["poly_offsets"][:],
                mask_bits=g["mask_bits"][:] if "mask_bits" in g else np.zeros((0,), np.uint8),
                mask_offsets=g["mask_offsets"][:] if "mask_offsets" in g else None,
                mask_rects=g["mask_rects"][:] if "mask_rects" in g else None,
                cell_ids=g["cell_ids"][:] if "cell_ids" in g else None,
                class_names=class_names,
                metadata=metadata,
            )

    def __repr__(self) -> str:
        return (
            f"Detections(n={len(self)}, masks={self.has_masks}, bitmasks={self.has_bitmasks}, "
            f"slide_id={self.metadata.get('slide_id', '?')!r})"
        )


class DetectionsBuilder:
    """Accumulates per-tile detections and packs them into a :class:`Detections`.

    Detections arrive tile-local; :meth:`add` translates them to global level-0
    coordinates using the tile's geometry before appending.
    """

    def __init__(self) -> None:
        self._centers: list[list[float]] = []
        self._bboxes: list[list[float]] = []
        self._confs: list[float] = []
        self._class_ids: list[int] = []
        self._tile_xy: list[list[int]] = []
        self._polys: list[np.ndarray] = []
        self._offsets: list[int] = [0]
        self._bits: list[np.ndarray] = []
        self._bit_offsets: list[int] = [0]
        self._mask_rects: list[list[int]] = []
        self.class_names: dict[int, str] = {}

    def add(self, tile: Tile, detections: Sequence[Detection]) -> None:
        for d in detections:
            gbox = tile.local_bbox_to_global(np.asarray(d.bbox, dtype=np.float64))
            gcenter = tile.local_to_global(np.asarray(d.center, dtype=np.float64))
            self._bboxes.append([float(v) for v in gbox])
            self._centers.append([float(gcenter[0]), float(gcenter[1])])
            self._confs.append(float(d.confidence))
            self._class_ids.append(int(d.class_id))
            self._tile_xy.append([int(tile.x0), int(tile.y0)])
            if d.mask is not None and d.mask.shape[0] >= 1:
                gpoly = tile.local_to_global(d.mask).astype(np.float32)
                self._polys.append(gpoly)
                self._offsets.append(self._offsets[-1] + gpoly.shape[0])
            else:
                self._offsets.append(self._offsets[-1])
            if d.bitmask is not None:
                # Packed straight away: a slide's raw masks are only ~1 bit per pixel.
                bits = np.packbits(d.bitmask.reshape(-1))
                gx, gy = tile.local_to_global(np.asarray(d.bitmask_xy, dtype=np.float64))
                self._bits.append(bits)
                self._bit_offsets.append(self._bit_offsets[-1] + bits.shape[0])
                self._mask_rects.append([int(round(gx)), int(round(gy)), *d.bitmask.shape])
            else:
                self._bit_offsets.append(self._bit_offsets[-1])
                self._mask_rects.append([0, 0, 0, 0])
            if d.class_name is not None:
                self.class_names[int(d.class_id)] = d.class_name

    def __len__(self) -> int:
        return len(self._confs)

    def build(self, metadata: dict | None = None) -> Detections:
        n = len(self._confs)
        if n == 0:
            return Detections.empty(metadata)
        poly_coords = (
            np.concatenate(self._polys, axis=0) if self._polys else np.zeros((0, 2), np.float32)
        )
        return Detections(
            centers=np.asarray(self._centers, dtype=np.float32),
            bboxes=np.asarray(self._bboxes, dtype=np.float32),
            confidences=np.asarray(self._confs, dtype=np.float32),
            class_ids=np.asarray(self._class_ids, dtype=np.int32),
            tile_xy=np.asarray(self._tile_xy, dtype=np.int32),
            poly_coords=poly_coords,
            poly_offsets=np.asarray(self._offsets, dtype=np.int64),
            mask_bits=np.concatenate(self._bits) if self._bits else np.zeros((0,), np.uint8),
            mask_offsets=np.asarray(self._bit_offsets, dtype=np.int64),
            mask_rects=np.asarray(self._mask_rects, dtype=np.int32),
            class_names=dict(self.class_names),
            metadata=metadata or {},
        )


def _jsonable(obj):
    """Best-effort conversion of a metadata dict to JSON-serialisable types."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)
