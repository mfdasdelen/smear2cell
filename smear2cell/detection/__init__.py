"""Cell detection: a standardised :class:`Detection` output and pluggable detectors.

Built-ins cover the common cases — :class:`YOLODetector` (deep learning),
:class:`OtsuNucleiDetector` (classical), and :class:`CallableDetector` (any Python
function). Custom detectors subclass :class:`Detector` and implement ``detect``.

``YOLODetector`` is re-exported lazily so this module imports without Ultralytics.
"""

from __future__ import annotations

from .base import Detection, Detector
from .callable_detector import CallableDetector
from .classical import OtsuNucleiDetector

__all__ = [
    "Detection",
    "Detector",
    "CallableDetector",
    "OtsuNucleiDetector",
    "YOLODetector",
]


def __getattr__(name: str):
    if name == "YOLODetector":
        from .yolo import YOLODetector

        return YOLODetector
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
