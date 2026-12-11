"""Reader for ordinary single-image files (PNG / JPEG / BMP / WebP / ...).

Loads the whole image into memory with Pillow and presents it as a one-level slide,
so the full pipeline (tiling → QC → detection → dedup → cropping) runs on a plain
image exactly as it does on a WSI. Intended for already-extracted fields or regions
saved as regular raster images — not for gigapixel slides (use OpenSlide/DZI there),
since the entire image is held in RAM.

Regular images carry no microns-per-pixel or objective-power metadata, so
magnification- and micron-based options are unavailable for them; use pixel units
(``level`` defaults to 0, ``crop_size`` in pixels).

``.tif`` / ``.tiff`` are deliberately *not* handled here — those route to OpenSlide,
which reads pyramidal (WSI) TIFFs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .array_reader import ArraySlideReader

#: Plain raster formats treated as single-image slides (never gigapixel WSIs).
IMAGE_SUFFIXES = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".gif", ".ppm", ".pgm"}
)


class ImageSlideReader(ArraySlideReader):
    """A single ordinary image file exposed as a one-level :class:`SlideReader`."""

    def __init__(
        self,
        path: str | Path,
        *,
        mpp: float | None = None,
        objective_power: float | None = None,
        pad_value: tuple[int, int, int] = (255, 255, 255),
    ) -> None:
        path = Path(path)
        # Allow large scientific images through Pillow's decompression-bomb guard.
        prev_limit = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = None
        try:
            with Image.open(path) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        finally:
            Image.MAX_IMAGE_PIXELS = prev_limit
        super().__init__(
            arr,
            mpp=mpp,
            objective_power=objective_power,
            slide_id=path.stem,
            pad_value=pad_value,
        )
        self.path = path
