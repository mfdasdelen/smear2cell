"""Rendering helpers: QC decision overlays and per-tile detection overlays.

Kept separate from the pipeline logic so visualisation is entirely optional (and
easy to restyle). All functions take/return numpy RGB arrays or write PNGs.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .detection.base import Detection
from .geometry import Tile
from .io.base import Thumbnail

# Defaults: accepted regions blue, rejected regions red (per the design brief).
ACCEPTED_RGBA = (0, 0, 255, 70)
REJECTED_RGBA = (255, 0, 0, 60)

# A small qualitative palette for colouring rejections by the method that failed.
_METHOD_PALETTE = [
    (214, 39, 40, 90),  # red
    (255, 127, 14, 90),  # orange
    (148, 103, 189, 90),  # purple
    (140, 86, 75, 90),  # brown
    (227, 119, 194, 90),  # pink
    (188, 189, 34, 90),  # olive
]


def save_image(image: np.ndarray, path: str | Path) -> Path:
    """Write an RGB uint8 array to ``path`` (creating parent dirs)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(path)
    return path


def render_qc_overlay(
    thumbnail: Thumbnail,
    tiles: Sequence[Tile],
    passed: Sequence[bool],
    failed_methods: Sequence[str | None] | None = None,
    *,
    color_by_method: bool = False,
) -> np.ndarray:
    """Draw the per-tile QC decision on the thumbnail.

    Accepted tiles are shaded blue, rejected tiles red. With ``color_by_method`` each
    rejecting method gets its own colour (a legend mapping is logged via the return —
    colours cycle through a small qualitative palette in first-seen order).
    """
    base = Image.fromarray(np.asarray(thumbnail.image, dtype=np.uint8)).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")
    sx, sy = thumbnail.scale_x, thumbnail.scale_y

    method_color: dict[str, tuple] = {}
    for k, tile in enumerate(tiles):
        fw, fh = tile.footprint
        x0, y0 = int(tile.x0 * sx), int(tile.y0 * sy)
        x1, y1 = int((tile.x0 + fw) * sx), int((tile.y0 + fh) * sy)
        if passed[k]:
            color = ACCEPTED_RGBA
        elif color_by_method and failed_methods is not None:
            method = failed_methods[k] or "rejected"
            if method not in method_color:
                method_color[method] = _METHOD_PALETTE[len(method_color) % len(_METHOD_PALETTE)]
            color = method_color[method]
        else:
            color = REJECTED_RGBA
        draw.rectangle([x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)], fill=color)

    out = Image.alpha_composite(base, overlay).convert("RGB")
    return np.asarray(out, dtype=np.uint8)


def render_detection_overlay(
    tile_image: np.ndarray,
    detections: Sequence[Detection],
    *,
    box_color=(255, 0, 0, 255),
    mask_fill=(0, 255, 0, 60),
    mask_outline=(0, 200, 0, 255),
) -> np.ndarray:
    """Draw detection boxes (and polygons, if present) on a tile image (local coords)."""
    canvas = Image.fromarray(np.asarray(tile_image, dtype=np.uint8)).convert("RGBA")
    draw = ImageDraw.Draw(canvas, "RGBA")
    for det in detections:
        if det.mask is not None and det.mask.shape[0] >= 3:
            pts = [(float(p[0]), float(p[1])) for p in det.mask]
            draw.polygon(pts, fill=mask_fill, outline=mask_outline)
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        draw.rectangle([x1, y1, x2, y2], outline=box_color, width=2)
    return np.asarray(canvas.convert("RGB"), dtype=np.uint8)
