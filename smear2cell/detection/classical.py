"""A classical, model-free nucleus detector (HSV saturation + Otsu + components).

This is the worked example from the design brief: convert the tile to HSV, threshold
the saturation channel (stained nuclei are vivid; cytoplasm and background are not),
clean up with morphology, and turn each connected component into a detection. It
needs no trained model — only OpenCV — and demonstrates that the detector interface
is not tied to deep learning.
"""

from __future__ import annotations

import numpy as np

from ..exceptions import MissingDependencyError
from .base import Detection, Detector


class OtsuNucleiDetector(Detector):
    """Detect stained nuclei by thresholding HSV saturation and labelling blobs.

    Parameters
    ----------
    min_area / max_area:
        Component area bounds in pixels (``max_area=None`` disables the upper bound).
    saturation_threshold:
        Fixed saturation threshold in ``[0, 255]``; ``None`` uses Otsu's method.
    morph_kernel:
        Elliptical kernel size for an open+close cleanup (<= 1 disables).
    class_name:
        Label attached to every detection.
    """

    name = "otsu_nuclei"

    def __init__(
        self,
        min_area: int = 80,
        max_area: int | None = None,
        saturation_threshold: int | None = None,
        morph_kernel: int = 3,
        class_name: str = "nucleus",
    ) -> None:
        self.min_area = int(min_area)
        self.max_area = max_area
        self.saturation_threshold = saturation_threshold
        self.morph_kernel = int(morph_kernel)
        self.class_name = class_name

    @staticmethod
    def _cv2():
        try:
            import cv2

            return cv2
        except ImportError as exc:  # pragma: no cover
            raise MissingDependencyError(
                "opencv-python-headless", "OtsuNucleiDetector", extra="opencv"
            ) from exc

    def detect(self, image: np.ndarray) -> list[Detection]:
        cv2 = self._cv2()
        rgb = np.ascontiguousarray(image[..., :3], dtype=np.uint8)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        sat = hsv[:, :, 1]

        if self.saturation_threshold is not None:
            _, mask = cv2.threshold(sat, int(self.saturation_threshold), 255, cv2.THRESH_BINARY)
        else:
            _, mask = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        if self.morph_kernel > 1:
            k = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (self.morph_kernel, self.morph_kernel)
            )
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

        n, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        detections: list[Detection] = []
        for label in range(1, n):  # 0 is background
            x, y, w, h, area = stats[label]
            if area < self.min_area:
                continue
            if self.max_area is not None and area > self.max_area:
                continue
            cx, cy = centroids[label]
            detections.append(
                Detection(
                    bbox=(float(x), float(y), float(x + w), float(y + h)),
                    confidence=1.0,
                    class_id=0,
                    class_name=self.class_name,
                    center=(float(cx), float(cy)),
                )
            )
        return detections

    def describe(self) -> dict:
        return {
            **super().describe(),
            "min_area": self.min_area,
            "max_area": self.max_area,
            "saturation_threshold": self.saturation_threshold,
            "morph_kernel": self.morph_kernel,
        }
