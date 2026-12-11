"""Ultralytics YOLO detector adapter (object detection and instance segmentation).

Wraps a YOLO / YOLO-seg model behind the :class:`Detector` interface. Ultralytics is
imported lazily, so the core package does not depend on it. Segmentation polygons,
when present, are carried through as detection masks (tile-local coordinates).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..exceptions import MissingDependencyError
from .base import Detection, Detector


def _import_yolo():
    try:
        from ultralytics import YOLO

        return YOLO
    except ImportError as exc:  # pragma: no cover
        raise MissingDependencyError("ultralytics", "YOLODetector", extra="yolo") from exc


class YOLODetector(Detector):
    """Detector backed by an Ultralytics YOLO model.

    Parameters
    ----------
    model:
        Path to a ``.pt`` checkpoint, or an already-constructed ``ultralytics.YOLO``.
    conf / iou:
        Confidence threshold and in-tile NMS IoU passed to ``model.predict``.
    imgsz:
        Inference image size; set it to the tile size for best results. ``None``
        lets Ultralytics use the model default.
    device:
        Ultralytics device id (e.g. ``"0"``, ``"cpu"``).
    """

    name = "yolo"

    def __init__(
        self,
        model: str | Path | object,
        *,
        conf: float = 0.25,
        iou: float = 0.5,
        imgsz: int | None = None,
        device: str = "cpu",
        name: str = "yolo",
    ) -> None:
        # Import Ultralytics only when we must build a model from a path; a
        # pre-constructed model can be injected without the dependency present.
        if isinstance(model, (str, Path)):
            self.model = _import_yolo()(str(model))
        else:
            self.model = model
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = imgsz
        self.device = device
        self.name = name
        self._model_ref = str(model) if isinstance(model, (str, Path)) else type(model).__name__
        self.class_names = dict(getattr(self.model, "names", {}) or {})

    def detect(self, image: np.ndarray) -> list[Detection]:
        return self.detect_batch([image])[0]

    def detect_batch(self, images: list[np.ndarray]) -> list[list[Detection]]:
        if not images:
            return []
        # smear2cell speaks RGB everywhere, but Ultralytics interprets a numpy array
        # as BGR (OpenCV convention). Flip to BGR so the model sees the correct
        # colours — critical for stain-dependent cell models (RGB-as-BGR detects
        # nothing). A contiguous copy avoids negative-stride issues downstream.
        sources = [np.ascontiguousarray(im[:, :, ::-1]) for im in images]
        kwargs = dict(source=sources, conf=self.conf, iou=self.iou, device=self.device, verbose=False)
        if self.imgsz is not None:
            kwargs["imgsz"] = self.imgsz
        results = self.model.predict(**kwargs)

        out: list[list[Detection]] = []
        for r in results:
            dets: list[Detection] = []
            boxes = getattr(r, "boxes", None)
            if boxes is None or len(boxes) == 0:
                out.append(dets)
                continue
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            classes = boxes.cls.cpu().numpy().astype(int)
            masks = r.masks.xy if getattr(r, "masks", None) is not None else None
            bitmasks = _tile_bitmasks(r) if masks is not None else None
            for i in range(xyxy.shape[0]):
                cid = int(classes[i])
                poly = masks[i] if masks is not None and i < len(masks) else None
                bitmask, bitmask_xy = None, (0, 0)
                if bitmasks is not None and i < bitmasks.shape[0]:
                    bitmask, bitmask_xy = _crop_to_box(bitmasks[i], xyxy[i])
                dets.append(
                    Detection(
                        bbox=tuple(float(v) for v in xyxy[i]),
                        confidence=float(confs[i]),
                        class_id=cid,
                        class_name=self.class_names.get(cid),
                        mask=poly,
                        bitmask=bitmask,
                        bitmask_xy=bitmask_xy,
                    )
                )
            out.append(dets)
        return out

    def describe(self) -> dict:
        return {
            **super().describe(),
            "model": self._model_ref,
            "conf": self.conf,
            "iou": self.iou,
            "imgsz": self.imgsz,
            "class_names": self.class_names,
        }


def _tile_bitmasks(result) -> np.ndarray:
    """The model's binary masks at the tile's own resolution, ``(N, H, W)`` bool.

    Ultralytics returns masks in the network-input frame; they are mapped back to the
    original tile (undoing any letterbox) when the two sizes differ.
    """
    data = result.masks.data
    if tuple(data.shape[1:]) != tuple(result.orig_shape[:2]):
        from ultralytics.utils import ops

        data = ops.scale_masks(data[None].float(), result.orig_shape[:2])[0] > 0.5
    return data.bool().cpu().numpy()


def _crop_to_box(mask: np.ndarray, box) -> tuple[np.ndarray, tuple[int, int]]:
    """Cut a full-tile mask down to its (outward-rounded) box; return it and its origin."""
    h, w = mask.shape
    x1, y1 = max(0, int(np.floor(box[0]))), max(0, int(np.floor(box[1])))
    x2, y2 = min(w, int(np.ceil(box[2]))), min(h, int(np.ceil(box[3])))
    return mask[y1:y2, x1:x2].copy(), (x1, y1)
