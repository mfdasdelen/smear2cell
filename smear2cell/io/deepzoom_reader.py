"""Deep Zoom Image (DZI) reader for Scopio-style tiled slides.

A DZI slide is a ``<name>.dzi`` XML descriptor next to a
``<name>_files/<level>/<col>_<row>.jpg`` tile tree. This reader stitches the JPEG
tiles on demand behind the :class:`SlideReader` interface, so the rest of the
pipeline never needs to know the slide is not a monolithic WSI.

DZI level numbering is the inverse of OpenSlide's: DZI ``max_level`` is full
resolution while DZI level 0 is a 1x1 thumbnail. We expose OpenSlide-style levels
where level 0 is full resolution and map level ``i`` to DZI ``max_level - i``.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image

from ..exceptions import SlideReadError
from ..geometry import SlideGeometry
from ..logging_utils import get_logger
from .base import SlideReader

_log = get_logger("io.deepzoom")


class DeepZoomReader(SlideReader):
    """Reader for a Deep Zoom Image (DZI) tile pyramid."""

    #: Pyramid levels whose long side is below this are hidden (the tiny top DZI
    #: levels down to 1x1 would otherwise become a degenerate "smallest level").
    MIN_LEVEL_LONG_SIDE = 1024

    def __init__(self, dzi_path: str | Path) -> None:
        dzi_path = Path(dzi_path)
        if not dzi_path.exists():
            raise SlideReadError(f"DZI descriptor not found: {dzi_path}")
        self.path = dzi_path
        self.slide_id = dzi_path.stem

        root = ET.parse(dzi_path).getroot()
        self.tile_size = int(root.get("TileSize"))
        self.overlap = int(root.get("Overlap", "0"))
        self.format = root.get("Format", "jpg")

        size_el = next((c for c in root if c.tag.endswith("Size")), None)
        if size_el is None:
            raise SlideReadError(f"no <Size> element in {dzi_path}")
        self.width = int(size_el.get("Width"))
        self.height = int(size_el.get("Height"))
        self.files_dir = dzi_path.with_name(dzi_path.stem + "_files")

        self.max_level = int(math.ceil(math.log2(max(self.width, self.height))))
        self.min_level = self.max_level
        for lvl in range(self.max_level, -1, -1):
            lw, lh = self._dzi_level_dim(lvl)
            if max(lw, lh) >= self.MIN_LEVEL_LONG_SIDE:
                self.min_level = lvl
            else:
                break

        n_levels = self.max_level - self.min_level + 1
        downsamples = tuple(float(1 << i) for i in range(n_levels))
        dims = tuple(self._dzi_level_dim(self.max_level - i) for i in range(n_levels))
        self._geometry = SlideGeometry(
            level0_size=(self.width, self.height),
            level_downsamples=downsamples,
            level_dimensions=dims,
        )

    def _dzi_level_dim(self, dzi_level: int) -> tuple[int, int]:
        factor = 1 << (self.max_level - dzi_level)
        return (
            int(math.ceil(self.width / factor)),
            int(math.ceil(self.height / factor)),
        )

    @property
    def geometry(self) -> SlideGeometry:
        return self._geometry

    def read_region(
        self, location: tuple[int, int], level: int, size: tuple[int, int]
    ) -> np.ndarray:
        if not 0 <= level < self._geometry.level_count:
            raise SlideReadError(f"level {level} out of range.")
        ds = 1 << level
        dzi_level = self.max_level - level
        level_dir = self.files_dir / str(dzi_level)
        lw, lh = self._dzi_level_dim(dzi_level)

        w, h = int(size[0]), int(size[1])
        out = Image.new("RGB", (max(w, 0), max(h, 0)), (255, 255, 255))
        if w <= 0 or h <= 0:
            return np.asarray(out, dtype=np.uint8)

        lx0 = int(location[0]) // ds
        ly0 = int(location[1]) // ds
        t, ov = self.tile_size, self.overlap
        col_start = max(0, lx0 // t)
        row_start = max(0, ly0 // t)
        col_end = min((lw - 1) // t, (lx0 + w - 1) // t)
        row_end = min((lh - 1) // t, (ly0 + h - 1) // t)

        for row in range(row_start, row_end + 1):
            for col in range(col_start, col_end + 1):
                tpath = level_dir / f"{col}_{row}.{self.format}"
                if not tpath.exists():
                    continue
                try:
                    tile = Image.open(tpath)
                    tile.load()
                except OSError as exc:
                    _log.warning("DZI tile read failed %s: %s; skipping", tpath, exc)
                    continue
                if tile.mode != "RGB":
                    tile = tile.convert("RGB")
                ox = ov if col > 0 else 0
                oy = ov if row > 0 else 0
                cw = min(t, lw - col * t)
                ch = min(t, lh - row * t)
                content = tile.crop((ox, oy, ox + cw, oy + ch))
                out.paste(content, (col * t - lx0, row * t - ly0))
        return np.asarray(out, dtype=np.uint8)
