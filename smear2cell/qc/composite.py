"""Composing multiple quality checks.

:func:`apply_qc` is the workhorse the tile-selection stage calls: it runs a list of
checks over a batch of tiles and returns one :class:`TileQCResult` per tile. Checks
are applied **in order with short-circuiting** — a tile that fails an early, cheap
check (e.g. brightness) is not handed to a later, expensive one (e.g. a GPU model),
which is exactly the "cheap prefilter first" optimisation from the reference.

:class:`CompositeQC` wraps several checks as a single :class:`QualityCheck` (logical
AND), useful for nesting or passing a bundle where one check is expected.
"""

from __future__ import annotations

import numpy as np

from .base import QCResult, QualityCheck, TileQCResult


def apply_qc(checks: list[QualityCheck], images: list[np.ndarray]) -> list[TileQCResult]:
    """Evaluate ``checks`` over ``images`` (short-circuiting) → one result per image."""
    n = len(images)
    per_tile: list[list[QCResult]] = [[] for _ in range(n)]
    passed = [True] * n
    if not checks:
        return [TileQCResult(passed=True, results=[]) for _ in range(n)]

    active = list(range(n))
    for check in checks:
        if not active:
            break
        sub_results = check.evaluate_batch([images[i] for i in active])
        still_active: list[int] = []
        for local, i in enumerate(active):
            r = sub_results[local]
            per_tile[i].append(r)
            if r.passed:
                still_active.append(i)
            else:
                passed[i] = False
        active = still_active
    return [TileQCResult(passed=passed[i], results=per_tile[i]) for i in range(n)]


class CompositeQC(QualityCheck):
    """Combine several checks into one that passes only if all of them pass."""

    name = "composite"

    def __init__(self, checks: list[QualityCheck], name: str | None = None) -> None:
        if not checks:
            raise ValueError("CompositeQC needs at least one check.")
        self.checks = list(checks)
        if name:
            self.name = name

    def evaluate(self, image: np.ndarray) -> QCResult:
        agg = apply_qc(self.checks, [image])[0]
        return QCResult(
            passed=agg.passed,
            score=None,
            reason=agg.reason,
            method=self.name,
            metrics={"failed_methods": agg.failed_methods},
        )

    def evaluate_batch(self, images: list[np.ndarray]) -> list[QCResult]:
        aggs = apply_qc(self.checks, images)
        return [
            QCResult(
                passed=a.passed,
                reason=a.reason,
                method=self.name,
                metrics={"failed_methods": a.failed_methods},
            )
            for a in aggs
        ]

    def describe(self) -> dict:
        return {**super().describe(), "checks": [c.describe() for c in self.checks]}
