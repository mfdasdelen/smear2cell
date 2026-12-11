"""Tissue / background detection on the slide thumbnail.

Tissue detection is a *pre-read* filter: it runs once on the low-resolution
thumbnail and prunes the tile grid down to tiles that overlap detected tissue, so
the pipeline never reads full-resolution background. This is the single biggest I/O
saving for sparse smears, which is why it is modelled separately from the per-tile
:class:`~smear2cell.qc.base.QualityCheck` list (those run on already-read tiles).

:class:`TissueDetector` is the pluggable interface; :class:`OtsuTissueDetector` is
the built-in default (inverted-grayscale Otsu threshold + morphology + small-blob
removal), ported from the reference pipeline.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..exceptions import MissingDependencyError
from ..geometry import Tile
from ..io.base import Thumbnail


class TissueDetector(ABC):
    """Produces a boolean tissue mask at thumbnail resolution."""

    name: str = "tissue"

    @abstractmethod
    def detect(self, thumbnail: np.ndarray) -> np.ndarray:
        """Return a ``(H, W)`` uint8 mask (0 = background, 255 = tissue)."""

    def describe(self) -> dict:
        return {"method": self.name, "type": type(self).__name__}


class OtsuTissueDetector(TissueDetector):
    """Inverted-grayscale threshold + morphology tissue mask (OpenCV-based).

    Parameters mirror the reference implementation:

    * ``gray_threshold`` — fixed threshold on the inverted grayscale thumbnail;
      ``None`` uses Otsu's method.
    * ``morph_close`` / ``morph_open`` — elliptical kernel sizes for gap filling and
      noise removal (set to <= 1 to disable each).
    * ``min_area_frac`` — drop connected components smaller than this fraction of the
      thumbnail area.
    """

    name = "tissue_otsu"

    def __init__(
        self,
        gray_threshold: int | None = None,
        morph_close: int = 15,
        morph_open: int = 7,
        min_area_frac: float = 0.005,
    ) -> None:
        self.gray_threshold = gray_threshold
        self.morph_close = morph_close
        self.morph_open = morph_open
        self.min_area_frac = min_area_frac

    @staticmethod
    def _cv2():
        try:
            import cv2

            return cv2
        except ImportError as exc:  # pragma: no cover
            raise MissingDependencyError(
                "opencv-python-headless", "OtsuTissueDetector", extra="opencv"
            ) from exc

    def detect(self, thumbnail: np.ndarray) -> np.ndarray:
        cv2 = self._cv2()
        rgb = np.ascontiguousarray(thumbnail[..., :3], dtype=np.uint8)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        gray_inv = 255 - gray

        if self.gray_threshold is not None:
            _, binary = cv2.threshold(
                gray_inv, int(self.gray_threshold), 255, cv2.THRESH_BINARY
            )
        else:
            _, binary = cv2.threshold(
                gray_inv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )

        if self.morph_close > 1:
            k = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (self.morph_close, self.morph_close)
            )
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)
        if self.morph_open > 1:
            k = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (self.morph_open, self.morph_open)
            )
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)

        min_area = self.min_area_frac * binary.shape[0] * binary.shape[1]
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        clean = np.zeros_like(binary)
        for cnt in contours:
            if cv2.contourArea(cnt) >= min_area:
                cv2.drawContours(clean, [cnt], -1, 255, thickness=cv2.FILLED)
        return clean

    def describe(self) -> dict:
        return {
            **super().describe(),
            "gray_threshold": self.gray_threshold,
            "morph_close": self.morph_close,
            "morph_open": self.morph_open,
            "min_area_frac": self.min_area_frac,
        }


def tile_tissue_fraction(mask: np.ndarray, tile: Tile, scale_x: float, scale_y: float) -> float:
    """Fraction of ``tile``'s footprint (in thumbnail coords) that is tissue."""
    h, w = mask.shape[:2]
    fw, fh = tile.footprint
    mx0 = max(0, int(tile.x0 * scale_x))
    my0 = max(0, int(tile.y0 * scale_y))
    mx1 = min(w, int((tile.x0 + fw) * scale_x) + 1)
    my1 = min(h, int((tile.y0 + fh) * scale_y) + 1)
    if mx1 <= mx0 or my1 <= my0:
        return 0.0
    sub = mask[my0:my1, mx0:mx1]
    return float((sub > 0).mean())


def filter_tiles_by_tissue(
    tiles: list[Tile], mask: np.ndarray, thumbnail: Thumbnail, min_fraction: float
) -> tuple[list[Tile], list[Tile]]:
    """Split ``tiles`` into ``(kept, rejected)`` by tissue coverage of the thumbnail mask."""
    kept, rejected = [], []
    for tile in tiles:
        frac = tile_tissue_fraction(mask, tile, thumbnail.scale_x, thumbnail.scale_y)
        (kept if frac >= min_fraction else rejected).append(tile)
    return kept, rejected
