"""Quality-control primitives: :class:`QCResult` and the :class:`QualityCheck` base.

A quality check inspects a single tile (RGB uint8 array) and returns a rich
:class:`QCResult` — not just a bool — so downstream code can record *why* a tile
was rejected, threshold on a continuous ``score``, and colour overlays per method.

Writing a custom check is deliberately trivial: subclass :class:`QualityCheck` and
implement :meth:`evaluate` (or duck-type the same signature). Nothing in the core
package needs to change to add a new check::

    class RedDominanceQC(QualityCheck):
        name = "red_dominance"

        def evaluate(self, image):
            frac = image[..., 0].mean() / (image.mean() + 1e-6)
            return QCResult(passed=frac < 1.2, score=float(frac), method=self.name)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


@dataclass
class QCResult:
    """Outcome of one quality check on one tile."""

    passed: bool
    score: float | None = None
    reason: str | None = None
    method: str = ""
    metrics: dict = field(default_factory=dict)

    def __bool__(self) -> bool:  # so `if result:` reads naturally
        return self.passed


@dataclass
class TileQCResult:
    """Aggregated verdict for one tile across every configured check.

    A tile passes only if *all* checks pass (logical AND). The individual
    :class:`QCResult` objects are retained so callers can see exactly which methods
    failed and with what scores.
    """

    passed: bool
    results: list[QCResult] = field(default_factory=list)

    @property
    def failed_methods(self) -> list[str]:
        return [r.method for r in self.results if not r.passed]

    @property
    def reason(self) -> str | None:
        reasons = [f"{r.method}: {r.reason}" for r in self.results if not r.passed and r.reason]
        return "; ".join(reasons) if reasons else None

    def __bool__(self) -> bool:
        return self.passed


class QualityCheck(ABC):
    """Base class for tile-level quality-control methods.

    Subclasses implement :meth:`evaluate` for a single tile. Override
    :meth:`evaluate_batch` when a vectorised or GPU-batched implementation is
    faster (e.g. a model that runs on a stack of tiles).
    """

    #: Short, stable identifier used in reasons and overlays.
    name: str = "qc"

    @abstractmethod
    def evaluate(self, image: np.ndarray) -> QCResult:
        """Return a :class:`QCResult` for a single ``(H, W, 3)`` uint8 tile."""

    def evaluate_batch(self, images: list[np.ndarray]) -> list[QCResult]:
        """Evaluate a batch of tiles. Default loops over :meth:`evaluate`."""
        return [self.evaluate(im) for im in images]

    def __call__(self, image: np.ndarray) -> QCResult:
        return self.evaluate(image)

    def describe(self) -> dict:
        """Serialisable description of this check (stored in output metadata)."""
        return {"method": self.name, "type": type(self).__name__}
