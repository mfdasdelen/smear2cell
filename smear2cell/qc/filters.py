"""Cheap, dependency-free CPU quality checks: brightness, saturation, focus.

These operate directly on numpy RGB arrays (no OpenCV needed) so they run anywhere
the core package is installed. Each is a thin, well-documented :class:`QualityCheck`.
"""

from __future__ import annotations

import numpy as np

from .base import QCResult, QualityCheck

_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _to_gray(image: np.ndarray) -> np.ndarray:
    """Luminosity grayscale of an RGB uint8 image, as float32 in [0, 255]."""
    return image.astype(np.float32) @ _LUMA


class BrightnessQC(QualityCheck):
    """Keep tiles whose mean grayscale brightness lies in ``(low, high)``.

    A cheap prefilter that drops tiles carrying no usable cells: too dark (staining
    or scan artifacts, densely overcrowded regions) or too bright (near-empty white
    background). Cell-bearing smear tiles typically sit in the middle of the range.
    """

    name = "brightness"

    def __init__(self, low: float = 120.0, high: float = 250.0) -> None:
        if low >= high:
            raise ValueError("low must be < high.")
        self.low = float(low)
        self.high = float(high)

    def evaluate(self, image: np.ndarray) -> QCResult:
        mean = float(_to_gray(image).mean())
        passed = self.low < mean < self.high
        reason = None
        if not passed:
            reason = "too dark" if mean <= self.low else "too bright"
        return QCResult(
            passed=passed,
            score=mean,
            reason=reason,
            method=self.name,
            metrics={"mean_brightness": mean},
        )

    def evaluate_batch(self, images: list[np.ndarray]) -> list[QCResult]:
        # Vectorised mean over each tile (tiles share a shape in the common case).
        return [self.evaluate(im) for im in images]

    def describe(self) -> dict:
        return {**super().describe(), "low": self.low, "high": self.high}


class SaturationQC(QualityCheck):
    """Keep tiles whose mean HSV saturation is at least ``min_saturation``.

    Stained cells are colourful; empty background and glass are near-grey (low
    saturation). Saturation is computed as ``(max-min)/max`` per pixel, matching the
    HSV 'S' channel, without an OpenCV dependency.
    """

    name = "saturation"

    def __init__(self, min_saturation: float = 0.05, max_saturation: float = 1.0) -> None:
        if not 0.0 <= min_saturation <= max_saturation <= 1.0:
            raise ValueError("require 0 <= min_saturation <= max_saturation <= 1.")
        self.min_saturation = float(min_saturation)
        self.max_saturation = float(max_saturation)

    def evaluate(self, image: np.ndarray) -> QCResult:
        rgb = image.astype(np.float32)
        cmax = rgb.max(axis=2)
        cmin = rgb.min(axis=2)
        sat = np.where(cmax > 0, (cmax - cmin) / np.maximum(cmax, 1e-6), 0.0)
        mean_sat = float(sat.mean())
        passed = self.min_saturation <= mean_sat <= self.max_saturation
        reason = None if passed else "insufficient staining/saturation"
        return QCResult(
            passed=passed,
            score=mean_sat,
            reason=reason,
            method=self.name,
            metrics={"mean_saturation": mean_sat},
        )

    def describe(self) -> dict:
        return {
            **super().describe(),
            "min_saturation": self.min_saturation,
            "max_saturation": self.max_saturation,
        }


class BlurQC(QualityCheck):
    """Reject out-of-focus tiles via the variance of the Laplacian.

    A sharp tile has strong high-frequency content (high Laplacian variance); a
    blurred / out-of-focus tile is smooth (low variance). Tiles with variance below
    ``min_variance`` are rejected. The Laplacian is a plain 4-neighbour numpy stencil.
    """

    name = "focus"

    def __init__(self, min_variance: float = 100.0) -> None:
        if min_variance < 0:
            raise ValueError("min_variance must be >= 0.")
        self.min_variance = float(min_variance)

    @staticmethod
    def _laplacian_variance(gray: np.ndarray) -> float:
        lap = (
            -4.0 * gray[1:-1, 1:-1]
            + gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
        )
        return float(lap.var()) if lap.size else 0.0

    def evaluate(self, image: np.ndarray) -> QCResult:
        var = self._laplacian_variance(_to_gray(image))
        passed = var >= self.min_variance
        reason = None if passed else "out of focus / blurry"
        return QCResult(
            passed=passed,
            score=var,
            reason=reason,
            method=self.name,
            metrics={"laplacian_variance": var},
        )

    def describe(self) -> dict:
        return {**super().describe(), "min_variance": self.min_variance}
