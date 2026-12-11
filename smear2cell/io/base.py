"""The slide-reader abstraction.

Everything above the I/O layer talks to slides through :class:`SlideReader`, a tiny
abstract interface modelled on the subset of OpenSlide the pipeline actually needs.
Concrete readers (OpenSlide, Deep Zoom, in-memory array) implement two things —
:pyattr:`geometry` and :meth:`read_region` — and inherit tiling-friendly helpers
(:meth:`read_tile`, :meth:`thumbnail`) for free.

``read_region`` returns an **RGB uint8 numpy array** (H, W, 3). numpy is the common
currency across QC, detection and cropping, so no backend leaks upward.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from PIL import Image

from ..exceptions import SlideReadError
from ..geometry import SlideGeometry, Tile
from ..logging_utils import get_logger

_log = get_logger("io")

# OpenSlide-style property keys, centralised so every reader speaks the same language.
PROP_MPP_X = "openslide.mpp-x"
PROP_MPP_Y = "openslide.mpp-y"
PROP_OBJECTIVE_POWER = "openslide.objective-power"


@dataclass(frozen=True)
class Thumbnail:
    """A low-resolution overview of a whole slide.

    ``scale_x``/``scale_y`` are thumbnail-pixels per level-0-pixel, i.e. multiply a
    level-0 coordinate by them to land on the thumbnail (used for QC overlays).
    """

    image: np.ndarray  # (H, W, 3) uint8 RGB
    scale_x: float
    scale_y: float
    level: int

    @property
    def size(self) -> tuple[int, int]:
        return (self.image.shape[1], self.image.shape[0])


class SlideReader(ABC):
    """Abstract, backend-agnostic reader for a whole-slide image."""

    #: Slide identifier (defaults to the file stem); used to name outputs.
    slide_id: str = "slide"

    # -- required surface ------------------------------------------------------
    @property
    @abstractmethod
    def geometry(self) -> SlideGeometry:
        """Pyramid dimensions + physical-resolution metadata for this slide."""

    @property
    def properties(self) -> Mapping[str, str]:
        """Raw backend properties (may be empty)."""
        return {}

    @abstractmethod
    def read_region(
        self, location: tuple[int, int], level: int, size: tuple[int, int]
    ) -> np.ndarray:
        """Read ``size`` (read-level px) at ``location`` (level-0 px); return RGB uint8.

        Implementations should raise :class:`SlideReadError` (not backend-specific
        exceptions) when a region cannot be decoded.
        """

    # -- convenience helpers (backend-independent) -----------------------------
    def read_tile(self, tile: Tile) -> np.ndarray:
        """Read a :class:`Tile` and return its RGB uint8 array."""
        return self.read_region(tile.read_location, tile.level, tile.read_size)

    def _downsample_level(
        self, level: int, max_size: int, num_workers: int, chunk: int
    ) -> np.ndarray:
        """Downsample a whole pyramid level to ``max_size`` (long side), chunk by chunk."""
        g = self.geometry
        lw, lh = g.level_dimensions[level]
        ds = g.level_downsamples[level]
        scale = min(1.0, max_size / max(lw, lh))
        ow, oh = max(1, round(lw * scale)), max(1, round(lh * scale))
        out = np.full((oh, ow, 3), 255, dtype=np.uint8)

        def _one(origin):
            lx, ly = origin
            cw, ch = min(chunk, lw - lx), min(chunk, lh - ly)
            x0, x1 = lx * ow // lw, (lx + cw) * ow // lw
            y0, y1 = ly * oh // lh, (ly + ch) * oh // lh
            if x1 <= x0 or y1 <= y0:
                return None
            region = self.read_region((int(round(lx * ds)), int(round(ly * ds))), level, (cw, ch))
            small = Image.fromarray(region).resize((x1 - x0, y1 - y0), Image.BOX)
            return y0, x0, np.asarray(small.convert("RGB"), dtype=np.uint8)

        origins = [(x, y) for y in range(0, lh, chunk) for x in range(0, lw, chunk)]
        with ThreadPoolExecutor(max_workers=max(1, num_workers)) as ex:
            for res in ex.map(_one, origins):
                if res is not None:
                    y0, x0, small = res
                    out[y0 : y0 + small.shape[0], x0 : x0 + small.shape[1]] = small
        return out

    def thumbnail(
        self, max_size: int = 2048, *, num_workers: int = 4, chunk: int = 4096
    ) -> Thumbnail:
        """Return a downsampled overview whose longest side is ~``max_size`` px.

        Reads the coarsest pyramid level that is still at least ``max_size`` on its
        long side (minimising bytes read). A level larger than one ``chunk`` is read
        chunk by chunk (``num_workers`` threads) and each chunk is downsampled straight
        into the output, so memory stays bounded even for single-level gigapixel
        slides, where the only level is full resolution.
        """
        if max_size <= 0:
            raise ValueError("max_size must be positive.")
        g = self.geometry
        level = 0
        for lvl in range(g.level_count):
            lw, lh = g.level_dimensions[lvl]
            if max(lw, lh) >= max_size:
                level = lvl
            else:
                break
        lw, lh = g.level_dimensions[level]
        if lw * lh <= chunk * chunk:
            img = Image.fromarray(self.read_region((0, 0), level, (lw, lh)))
            img.thumbnail((max_size, max_size), Image.BILINEAR)
            out = np.asarray(img.convert("RGB"), dtype=np.uint8)
        else:
            out = self._downsample_level(level, max_size, num_workers, chunk)
        return Thumbnail(
            image=out,
            scale_x=out.shape[1] / g.width,
            scale_y=out.shape[0] / g.height,
            level=level,
        )

    # -- lifecycle -------------------------------------------------------------
    def close(self) -> None:  # noqa: D401 - optional override
        """Release backend resources. Safe to call more than once."""

    def __enter__(self) -> SlideReader:
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False

    def __repr__(self) -> str:
        g = self.geometry
        return (
            f"{type(self).__name__}(slide_id={self.slide_id!r}, "
            f"size={g.level0_size}, levels={g.level_count})"
        )


def _pil_to_rgb_array(img: Image.Image) -> np.ndarray:
    """Convert a PIL image to a contiguous RGB uint8 array."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def extract_resolution_metadata(
    props: Mapping[str, str],
) -> tuple[float | None, float | None, float | None]:
    """Pull ``(mpp_x, mpp_y, objective_power)`` from OpenSlide-style properties."""

    def _f(key: str) -> float | None:
        val = props.get(key)
        if val in (None, ""):
            return None
        try:
            return float(val)
        except (TypeError, ValueError):
            _log.debug("could not parse property %s=%r as float", key, val)
            return None

    return _f(PROP_MPP_X), _f(PROP_MPP_Y), _f(PROP_OBJECTIVE_POWER)


__all__ = [
    "SlideReader",
    "Thumbnail",
    "SlideReadError",
    "extract_resolution_metadata",
    "_pil_to_rgb_array",
]
