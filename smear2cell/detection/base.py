"""Detection primitives: the :class:`Detection` record and :class:`Detector` base.

A detector receives a tile image (RGB uint8) and returns a list of
:class:`Detection` objects in **tile-local** coordinates. The pipeline is
responsible for translating those into global slide coordinates (via
:meth:`Tile.local_bbox_to_global`), so detectors stay simple and frame-agnostic.

Any object detector, instance segmenter, classical image-processing routine, or
plain Python function can act as a :class:`Detector` — subclass it, or wrap a
callable with :class:`~smear2cell.detection.callable_detector.CallableDetector`.
The standardised output means the rest of the pipeline is identical regardless of
how detections were produced.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Detection:
    """One detected object in a single coordinate frame (tile-local by default).

    Attributes
    ----------
    bbox: ``(x1, y1, x2, y2)`` axis-aligned box.
    confidence: detector score in ``[0, 1]`` (``1.0`` for score-less detectors).
    class_id: integer class label (``0`` for single-class detectors).
    class_name: optional human-readable class name.
    center: ``(x, y)`` centre; derived from ``bbox`` when omitted.
    mask: optional ``(N, 2)`` polygon (segmentation contour) in the same frame.
    bitmask: optional ``(H, W)`` boolean segmentation mask as the model produced it,
        cropped to the box; its top-left pixel sits at ``bitmask_xy`` in the same frame.
    metadata: free-form per-detection extras.
    """

    bbox: tuple[float, float, float, float]
    confidence: float = 1.0
    class_id: int = 0
    class_name: str | None = None
    center: tuple[float, float] | None = None
    mask: np.ndarray | None = None
    bitmask: np.ndarray | None = None
    bitmask_xy: tuple[int, int] = (0, 0)
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        x1, y1, x2, y2 = self.bbox
        self.bbox = (float(x1), float(y1), float(x2), float(y2))
        if self.center is None:
            self.center = ((x1 + x2) * 0.5, (y1 + y2) * 0.5)
        else:
            self.center = (float(self.center[0]), float(self.center[1]))
        self.confidence = float(self.confidence)
        self.class_id = int(self.class_id)
        if self.mask is not None:
            self.mask = np.asarray(self.mask, dtype=np.float32).reshape(-1, 2)
        if self.bitmask is not None:
            self.bitmask = np.asarray(self.bitmask, dtype=bool)
            self.bitmask_xy = (int(self.bitmask_xy[0]), int(self.bitmask_xy[1]))


class Detector(ABC):
    """Base class for cell detectors."""

    #: Short, stable identifier stored in detection metadata.
    name: str = "detector"

    @abstractmethod
    def detect(self, image: np.ndarray) -> list[Detection]:
        """Detect objects in one ``(H, W, 3)`` uint8 tile; return tile-local detections."""

    def detect_batch(self, images: list[np.ndarray]) -> list[list[Detection]]:
        """Detect over a batch of tiles. Override for GPU-batched detectors."""
        return [self.detect(im) for im in images]

    def describe(self) -> dict:
        """Serialisable detector description, stored in the detections' metadata."""
        return {"detector": self.name, "type": type(self).__name__}
