"""Stage 3: cut single-cell crops from the slide and record their metadata.

Given a (usually deduplicated) :class:`Detections`, :func:`extract_cells` cuts one
crop per detection, writes the images, and returns a :class:`CellTable` mapping each
crop back to its source cell.

Design notes:

* Crops are read at level 0 and cut **border-safely** — the read rectangle is
  clamped to the slide and pasted into a white canvas — so cells at the slide edge
  are never dropped and no out-of-bounds coordinate reaches the backend.
* Reads are parallelised across a thread pool (WSI decode is I/O bound), matching the
  reference cropper. The full-resolution slide is never loaded into memory.
* Crop size can be given in pixels or microns (converted via the slide's ``mpp``),
  in center or bounding-box mode, with optional context padding and a final resize.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .celltable import CellTable
from .config import CropConfig, ExecutionConfig
from .detections import Detections
from .geometry import SlideGeometry
from .io.base import SlideReader
from .logging_utils import get_logger

_log = get_logger("extraction")


def sample_indices(
    n: int, max_cells: int, ratio: float, rng: np.random.Generator
) -> np.ndarray:
    """Reproducible subsample of ``[0, n)`` (``max_cells<=0`` and ``ratio>=1`` = no cap)."""
    if n == 0:
        return np.zeros((0,), dtype=np.int64)
    caps = [n]
    if max_cells > 0:
        caps.append(max_cells)
    if 0.0 < ratio < 1.0:
        caps.append(max(1, int(round(ratio * n))))
    k = min(caps)
    if k >= n:
        return np.arange(n, dtype=np.int64)
    return np.sort(rng.choice(n, size=k, replace=False)).astype(np.int64)


def resolve_crop_size(config: CropConfig, geometry: SlideGeometry) -> int:
    """Crop side length in level-0 pixels (from ``crop_size`` or ``crop_size_um``)."""
    if config.crop_size is not None:
        return int(config.crop_size)
    return geometry.microns_to_pixels(config.crop_size_um)


def crop_region(
    reader: SlideReader,
    x0: int,
    y0: int,
    width: int,
    height: int,
    pad_value: tuple[int, int, int],
) -> np.ndarray:
    """Read a level-0 rectangle, padding out-of-bounds areas with ``pad_value``."""
    W, H = reader.geometry.level0_size
    canvas = np.empty((height, width, 3), dtype=np.uint8)
    canvas[:] = np.asarray(pad_value, dtype=np.uint8)
    rx0, ry0 = max(0, x0), max(0, y0)
    rx1, ry1 = min(W, x0 + width), min(H, y0 + height)
    if rx1 > rx0 and ry1 > ry0:
        region = reader.read_region((rx0, ry0), 0, (rx1 - rx0, ry1 - ry0))
        canvas[ry0 - y0 : ry1 - y0, rx0 - x0 : rx1 - x0] = region
    return canvas


def _crop_window(
    detections: Detections, i: int, base: int, config: CropConfig
) -> tuple[int, int, int, int]:
    """Return the ``(x0, y0, w, h)`` level-0 window for detection ``i``."""
    if config.mode == "center":
        cx, cy = detections.centers[i]
        half = base // 2
        return int(round(cx)) - half, int(round(cy)) - half, base, base
    x1, y1, x2, y2 = detections.bboxes[i]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    px, py = bw * config.context, bh * config.context
    x0 = int(round(x1 - px))
    y0 = int(round(y1 - py))
    w = max(1, int(round(bw + 2 * px)))
    h = max(1, int(round(bh + 2 * py)))
    return x0, y0, w, h


def _cell_mask(poly: np.ndarray, x0: int, y0: int, w: int, h: int, config: CropConfig):
    """The cell's outline (level-0 polygon) rasterised into its crop window, or None."""
    if poly.shape[0] < 3:
        return None
    m = Image.new("L", (w, h), 0)
    ImageDraw.Draw(m).polygon([(float(x) - x0, float(y) - y0) for x, y in poly], fill=255)
    if config.output_size is not None:
        m = m.resize((config.output_size, config.output_size), Image.NEAREST)
    return m


def _finalise(img: np.ndarray, config: CropConfig) -> Image.Image:
    pil = Image.fromarray(img)
    if config.output_size is not None:
        pil = pil.resize((config.output_size, config.output_size), Image.BILINEAR)
    return pil


def extract_cells(
    reader: SlideReader,
    detections: Detections,
    output_dir: str | Path,
    *,
    config: CropConfig | None = None,
    execution: ExecutionConfig | None = None,
    indices: np.ndarray | None = None,
    slide_id: str | None = None,
    detector_name: str = "",
    write_images: bool = True,
    skip_existing: bool = False,
) -> CellTable:
    """Crop cells for ``detections`` into ``output_dir``; return a :class:`CellTable`.

    ``indices`` restricts extraction to a subset (e.g. a random subsample). When
    ``write_images`` is False only the metadata table is produced (a dry run).
    """
    config = config or CropConfig()
    execution = execution or ExecutionConfig()
    geometry = reader.geometry
    slide_id = slide_id or reader.slide_id
    base = resolve_crop_size(config, geometry)
    ext = "jpg" if config.image_format == "jpeg" else config.image_format

    idxs = (
        np.arange(len(detections), dtype=np.int64)
        if indices is None
        else np.asarray(indices, dtype=np.int64)
    )

    out_dir = Path(output_dir)
    if write_images:
        out_dir.mkdir(parents=True, exist_ok=True)

    save_kwargs: dict = {}
    if ext in ("jpg", "webp"):
        save_kwargs["quality"] = config.jpeg_quality

    def _one(i: int) -> dict:
        i = int(i)
        cx, cy = int(round(float(detections.centers[i, 0]))), int(round(float(detections.centers[i, 1])))
        x1, y1, x2, y2 = (float(v) for v in detections.bboxes[i])
        crop_path = mask_path = ""
        if write_images:
            fname = f"{slide_id}_cell{i:06d}_x{cx}_y{cy}.{ext}"
            fpath = out_dir / fname
            crop_path = str(fpath)
            x0, y0, w, h = _crop_window(detections, i, base, config)
            if not (skip_existing and fpath.exists()):
                img = crop_region(reader, x0, y0, w, h, config.pad_value)
                _finalise(img, config).save(fpath, **save_kwargs)
            if config.save_masks and detections.has_masks:
                mpath = fpath.with_name(f"{fpath.stem}_mask.png")
                if skip_existing and mpath.exists():
                    mask_path = str(mpath)
                else:
                    m = _cell_mask(detections.polygon(i), x0, y0, w, h, config)
                    if m is not None:
                        m.save(mpath)
                        mask_path = str(mpath)
        return {
            "cell_id": i,
            "slide_id": slide_id,
            "x": float(cx),
            "y": float(cy),
            "width": x2 - x1,
            "height": y2 - y1,
            "confidence": float(detections.confidences[i]),
            "class_id": int(detections.class_ids[i]),
            "class": detections.class_name(i),
            "detector": detector_name or detections.metadata.get("detector", ""),
            "tile_x": int(detections.tile_xy[i, 0]),
            "tile_y": int(detections.tile_xy[i, 1]),
            "crop_path": crop_path,
            "mask_path": mask_path,
        }

    if execution.num_workers <= 1 or idxs.size <= 1:
        rows = [_one(i) for i in idxs]
    else:
        with ThreadPoolExecutor(max_workers=execution.num_workers) as ex:
            rows = list(ex.map(_one, [int(i) for i in idxs]))

    _log.info("extracted %d cells for %s", len(rows), slide_id)
    return CellTable(rows)
