"""YOLODetector adapter behaviour, tested with a fake model (no Ultralytics needed).

The key regression guard: Ultralytics reads numpy arrays as BGR, while smear2cell is
RGB throughout, so the adapter must flip channels before calling ``predict`` — feeding
RGB-as-BGR makes stain-dependent cell models detect nothing.
"""

import numpy as np
import pytest

from smear2cell.detection.yolo import YOLODetector


class _FakeBoxes:
    def __init__(self, xyxy, conf, cls):
        import types

        def arr(a):
            return types.SimpleNamespace(cpu=lambda: types.SimpleNamespace(numpy=lambda: a))

        self.xyxy = arr(np.asarray(xyxy, dtype=np.float32))
        self.conf = arr(np.asarray(conf, dtype=np.float32))
        self.cls = arr(np.asarray(cls, dtype=np.float32))

    def __len__(self):
        return len(self.xyxy.cpu().numpy())


class _FakeResult:
    def __init__(self, boxes=None):
        self.boxes = boxes
        self.masks = None


class _FakeModel:
    names = {0: "wbc"}

    def __init__(self):
        self.seen_source = None
        self.seen_kwargs = None

    def predict(self, source, **kwargs):
        self.seen_source = source
        self.seen_kwargs = kwargs
        # one detection for the first image, none for the rest
        results = []
        for i in range(len(source)):
            if i == 0:
                results.append(_FakeResult(_FakeBoxes([[1, 2, 3, 4]], [0.8], [0])))
            else:
                results.append(_FakeResult(None))
        return results


def test_yolo_adapter_flips_rgb_to_bgr():
    model = _FakeModel()
    det = YOLODetector(model, conf=0.3, iou=0.4, imgsz=512, device="cpu")
    rgb = np.zeros((8, 8, 3), np.uint8)
    rgb[..., 0] = 10  # R
    rgb[..., 1] = 20  # G
    rgb[..., 2] = 30  # B

    det.detect_batch([rgb])
    sent = model.seen_source[0]
    # Ultralytics wants BGR: the sent array must be the channel-reversed input.
    assert np.array_equal(sent, rgb[:, :, ::-1])
    assert sent[0, 0, 0] == 30 and sent[0, 0, 2] == 10  # B first, R last
    # predict received our thresholds
    assert model.seen_kwargs["conf"] == 0.3 and model.seen_kwargs["imgsz"] == 512


def test_yolo_adapter_parses_detections_and_classes():
    det = YOLODetector(_FakeModel())
    out = det.detect_batch([np.zeros((8, 8, 3), np.uint8), np.zeros((8, 8, 3), np.uint8)])
    assert len(out) == 2
    assert len(out[0]) == 1 and len(out[1]) == 0
    d = out[0][0]
    assert d.bbox == (1.0, 2.0, 3.0, 4.0)
    assert d.confidence == pytest.approx(0.8)
    assert d.class_name == "wbc"


def test_injected_model_needs_no_ultralytics():
    # constructing with a model instance must not require the ultralytics import
    det = YOLODetector(_FakeModel(), name="seg")
    assert det.name == "seg"
    assert det.class_names == {0: "wbc"}


def test_yolo_adapter_keeps_the_model_mask_cropped_to_the_box():
    torch = pytest.importorskip("torch")
    import types

    full = torch.zeros((1, 8, 8))
    full[0, 3:6, 2:4] = 1
    result = _FakeResult(_FakeBoxes([[1.5, 2.2, 4.0, 6.0]], [0.9], [0]))
    result.masks = types.SimpleNamespace(xy=[np.array([[2, 3], [4, 3], [4, 6]], np.float32)], data=full)
    result.orig_shape = (8, 8)

    class _Model(_FakeModel):
        def predict(self, source, **kwargs):
            return [result]

    d = YOLODetector(_Model()).detect_batch([np.zeros((8, 8, 3), np.uint8)])[0][0]
    assert d.bitmask_xy == (1, 2)                       # box floor-rounded outward
    assert d.bitmask.shape == (4, 3)                    # rows 2..5, cols 1..3
    assert np.array_equal(d.bitmask, full[0, 2:6, 1:4].numpy().astype(bool))
