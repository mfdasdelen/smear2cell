"""Quality control tuned for peripheral-blood smears.

These checks were developed and validated against the MLL peripheral-blood tile
quality dataset (10k 512x512 tiles labelled good/bad). The three failure modes there
are: too-empty tiles (bright, few cells), too-dense/thick tiles (dark, overcrowded),
and out-of-focus / artifact tiles. They are separated well by **brightness**,
**cell-edge density** (a far better "cell density" proxy than raw foreground
coverage), and **focus** (variance of the Laplacian).

Two ready-made options:

* :func:`peripheral_blood_qc` — an interpretable brightness/density/blur band rule
  (test balanced accuracy ~0.82, recall of good tiles ~0.89).
* :class:`BloodTileQC` — a compact logistic model over four cheap CV features
  (brightness, edge density, focus, contrast) with baked-in weights, no model file
  and no scikit-learn at inference (test balanced accuracy ~0.85, AUC ~0.92).

:class:`EdgeDensityQC` is the reusable edge-density check used by both.
"""

from __future__ import annotations

import math

import numpy as np

from ..exceptions import MissingDependencyError
from .base import QCResult, QualityCheck


def _cv2():
    try:
        import cv2

        return cv2
    except ImportError as exc:  # pragma: no cover
        raise MissingDependencyError(
            "opencv-python-headless", "peripheral-blood QC (edge density)", extra="opencv"
        ) from exc


def _gray(cv2, image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.ascontiguousarray(image[..., :3], dtype=np.uint8), cv2.COLOR_RGB2GRAY)


def _edge_density(cv2, gray: np.ndarray, low: int, high: int) -> float:
    return float((cv2.Canny(gray, low, high) > 0).mean())


class EdgeDensityQC(QualityCheck):
    """Keep tiles whose Canny edge density is within ``[min, max]``.

    Edge density (fraction of edge pixels) measures cell-boundary content: near-empty
    tiles have very few edges, while well-populated monolayers are edge-rich. On the
    peripheral-blood dataset this is the single strongest "density" signal (AUC 0.76),
    unlike raw foreground fraction (AUC ~0.52).
    """

    name = "edge_density"

    def __init__(
        self,
        min_edge_density: float = 0.024,
        max_edge_density: float = 1.0,
        canny_low: int = 50,
        canny_high: int = 150,
    ) -> None:
        if not 0.0 <= min_edge_density <= max_edge_density <= 1.0:
            raise ValueError("require 0 <= min <= max <= 1.")
        self.min_edge_density = float(min_edge_density)
        self.max_edge_density = float(max_edge_density)
        self.canny_low = int(canny_low)
        self.canny_high = int(canny_high)

    def evaluate(self, image: np.ndarray) -> QCResult:
        cv2 = _cv2()
        ed = _edge_density(cv2, _gray(cv2, image), self.canny_low, self.canny_high)
        passed = self.min_edge_density <= ed <= self.max_edge_density
        reason = None
        if not passed:
            reason = "too few cells (sparse)" if ed < self.min_edge_density else "overcrowded"
        return QCResult(
            passed=passed, score=ed, reason=reason, method=self.name,
            metrics={"edge_density": ed},
        )

    def describe(self) -> dict:
        return {
            **super().describe(),
            "min_edge_density": self.min_edge_density,
            "max_edge_density": self.max_edge_density,
        }


class BloodTileQC(QualityCheck):
    """Compact logistic QC for peripheral-blood tiles (brightness/edge/focus/contrast).

    Runs four cheap CV features through a logistic model whose weights were fit on the
    MLL peripheral-blood quality dataset and **baked in** here (no scikit-learn or model
    file needed). A tile passes when its predicted probability of being *good* is at
    least ``threshold``. Raise ``threshold`` for higher precision (fewer bad tiles kept),
    lower it for higher recall (fewer good tiles dropped).
    """

    name = "blood_tile"

    # --- constants fit on the MLL peripheral-blood quality dataset ---
    # (test balanced accuracy 0.847 / recall 0.889; derivation in
    #  process_smears/qc_tuning/RESULTS.md)
    BRIGHTNESS_CENTER = 210.6747
    # weights for features [-|brightness - center|, log1p(edge_density), log1p(blur_lap), contrast]
    WEIGHTS = (0.129146, 23.142656, 2.220382, -0.083032)
    BIAS = -5.551447

    def __init__(self, threshold: float = 0.5, canny_low: int = 50, canny_high: int = 150) -> None:
        if not 0.0 < threshold < 1.0:
            raise ValueError("threshold must be in (0, 1).")
        self.threshold = float(threshold)
        self.canny_low = int(canny_low)
        self.canny_high = int(canny_high)

    def evaluate(self, image: np.ndarray) -> QCResult:
        cv2 = _cv2()
        gray = _gray(cv2, image)
        brightness = float(gray.mean())
        contrast = float(gray.std())
        blur_lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        edge_density = _edge_density(cv2, gray, self.canny_low, self.canny_high)

        feats = (
            -abs(brightness - self.BRIGHTNESS_CENTER),
            math.log1p(edge_density),
            math.log1p(blur_lap),
            contrast,
        )
        z = sum(w * f for w, f in zip(self.WEIGHTS, feats, strict=True)) + self.BIAS
        score = 1.0 / (1.0 + math.exp(-z))  # P(good)
        passed = score >= self.threshold
        return QCResult(
            passed=passed,
            score=score,
            reason=None if passed else "low blood-tile quality score",
            method=self.name,
            metrics={
                "score": score,
                "brightness": brightness,
                "edge_density": edge_density,
                "blur_lap": blur_lap,
                "contrast": contrast,
            },
        )

    def describe(self) -> dict:
        return {**super().describe(), "threshold": self.threshold}


def peripheral_blood_qc(
    brightness: tuple[float, float] = (192.0, 225.0),
    min_edge_density: float = 0.024,
    min_focus: float = 18.0,
) -> list[QualityCheck]:
    """Interpretable brightness/density/focus band rule tuned for peripheral blood.

    Returns an ordered QC list (cheap checks first) suitable for
    ``processor.select_tiles(qc=peripheral_blood_qc())``. Defaults reproduce the
    dataset-tuned operating point (~0.82 balanced accuracy, ~0.89 recall of good
    tiles). For the higher-accuracy model-based option use :class:`BloodTileQC`.
    """
    from .filters import BlurQC, BrightnessQC

    return [
        BrightnessQC(low=brightness[0], high=brightness[1]),
        EdgeDensityQC(min_edge_density=min_edge_density),
        BlurQC(min_variance=min_focus),
    ]
