"""Wrap any Python function as a :class:`Detector`.

Lets users drop in a classical or bespoke detection routine without subclassing::

    def detect_nuclei(tile):
        # ... return a list of Detection (or (x1,y1,x2,y2[,conf]) tuples)
        ...

    detections = processor.detect_cells(tiles, detector=CallableDetector(detect_nuclei))

The wrapped callable may return :class:`Detection` objects directly, or lightweight
tuples/arrays which are coerced to :class:`Detection`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from .base import Detection, Detector

DetectFn = Callable[[np.ndarray], Sequence]


def _coerce(obj) -> Detection:
    if isinstance(obj, Detection):
        return obj
    seq = list(obj)
    if len(seq) < 4:
        raise ValueError(
            "callable detection must be a Detection or a (x1,y1,x2,y2[,conf[,class_id]]) sequence."
        )
    bbox = tuple(float(v) for v in seq[:4])
    conf = float(seq[4]) if len(seq) > 4 else 1.0
    class_id = int(seq[5]) if len(seq) > 5 else 0
    return Detection(bbox=bbox, confidence=conf, class_id=class_id)


class CallableDetector(Detector):
    """Adapts a ``callable(image) -> list[...]`` into the :class:`Detector` interface."""

    def __init__(self, fn: DetectFn, *, name: str = "callable", batch_fn: Callable | None = None):
        self._fn = fn
        self._batch_fn = batch_fn
        self.name = name

    def detect(self, image: np.ndarray) -> list[Detection]:
        return [_coerce(d) for d in self._fn(image)]

    def detect_batch(self, images: list[np.ndarray]) -> list[list[Detection]]:
        if self._batch_fn is not None:
            return [[_coerce(d) for d in dets] for dets in self._batch_fn(images)]
        return super().detect_batch(images)

    def describe(self) -> dict:
        fn_name = getattr(self._fn, "__name__", repr(self._fn))
        return {**super().describe(), "callable": fn_name}
