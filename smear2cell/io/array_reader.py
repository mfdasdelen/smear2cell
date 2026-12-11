"""An in-memory slide reader backed by numpy arrays.

:class:`ArraySlideReader` implements the full :class:`SlideReader` contract over one
or more numpy arrays held in RAM. It needs no WSI backend, which makes it the
workhorse for the test-suite (build a small synthetic slide, run the whole pipeline
on it) and a handy way to feed already-loaded images into smear2cell.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..exceptions import ConfigurationError
from ..geometry import SlideGeometry
from .base import SlideReader


class ArraySlideReader(SlideReader):
    """A slide whose pixels live in memory as RGB uint8 array(s).

    Parameters
    ----------
    image:
        Level-0 image, shape ``(H, W, 3)`` uint8 (a 2-D grayscale array is
        broadcast to RGB).
    mpp:
        Microns per pixel at level 0 (optional; enables micron-based crops).
    objective_power:
        Native magnification (optional; enables magnification-based tiling).
    pad_value:
        RGB fill for out-of-bounds reads (defaults to white, matching WSI backends).
    """

    def __init__(
        self,
        image: np.ndarray,
        *,
        mpp: float | None = None,
        objective_power: float | None = None,
        slide_id: str = "array",
        pad_value: tuple[int, int, int] = (255, 255, 255),
    ) -> None:
        self.slide_id = slide_id
        self._pad = np.asarray(pad_value, dtype=np.uint8)
        self._levels = [self._as_rgb(image)]
        self._downsamples = [1.0]
        self._mpp = mpp
        self._objective_power = objective_power
        self._geometry = self._build_geometry()

    @classmethod
    def from_levels(
        cls,
        levels: Sequence[np.ndarray],
        *,
        downsamples: Sequence[float] | None = None,
        mpp: float | None = None,
        objective_power: float | None = None,
        slide_id: str = "array",
        pad_value: tuple[int, int, int] = (255, 255, 255),
    ) -> ArraySlideReader:
        """Build a multi-level (pyramid) reader from an explicit list of levels."""
        if not levels:
            raise ConfigurationError("levels must contain at least the level-0 image.")
        obj = cls.__new__(cls)
        obj.slide_id = slide_id
        obj._pad = np.asarray(pad_value, dtype=np.uint8)
        obj._levels = [cls._as_rgb(lv) for lv in levels]
        if downsamples is None:
            w0 = obj._levels[0].shape[1]
            downsamples = [w0 / lv.shape[1] for lv in obj._levels]
        if len(downsamples) != len(obj._levels):
            raise ConfigurationError("downsamples length must match number of levels.")
        obj._downsamples = [float(d) for d in downsamples]
        obj._mpp = mpp
        obj._objective_power = objective_power
        obj._geometry = obj._build_geometry()
        return obj

    @staticmethod
    def _as_rgb(image: np.ndarray) -> np.ndarray:
        arr = np.asarray(image)
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        if arr.ndim != 3 or arr.shape[2] not in (3, 4):
            raise ConfigurationError(
                f"image must be (H,W), (H,W,3) or (H,W,4); got shape {arr.shape}."
            )
        if arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(arr)

    def _build_geometry(self) -> SlideGeometry:
        h0, w0 = self._levels[0].shape[:2]
        dims = tuple((lv.shape[1], lv.shape[0]) for lv in self._levels)
        return SlideGeometry(
            level0_size=(w0, h0),
            level_downsamples=tuple(self._downsamples),
            level_dimensions=dims,
            mpp_x=self._mpp,
            mpp_y=self._mpp,
            objective_power=self._objective_power,
        )

    @property
    def geometry(self) -> SlideGeometry:
        return self._geometry

    def read_region(
        self, location: tuple[int, int], level: int, size: tuple[int, int]
    ) -> np.ndarray:
        if not 0 <= level < len(self._levels):
            raise ConfigurationError(f"level {level} out of range.")
        arr = self._levels[level]
        ds = self._downsamples[level]
        lh, lw = arr.shape[:2]
        w, h = int(size[0]), int(size[1])
        out = np.empty((h, w, 3), dtype=np.uint8)
        out[:] = self._pad
        if w <= 0 or h <= 0:
            return out
        lx0 = int(round(location[0] / ds))
        ly0 = int(round(location[1] / ds))
        sx0, sy0 = max(0, lx0), max(0, ly0)
        sx1, sy1 = min(lw, lx0 + w), min(lh, ly0 + h)
        if sx1 > sx0 and sy1 > sy0:
            out[sy0 - ly0 : sy1 - ly0, sx0 - lx0 : sx1 - lx0] = arr[sy0:sy1, sx0:sx1]
        return out
