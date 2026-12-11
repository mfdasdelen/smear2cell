import numpy as np
import pytest

from smear2cell.detection import (
    CallableDetector,
    Detection,
    Detector,
    OtsuNucleiDetector,
)
from smear2cell.detections import DetectionsBuilder
from smear2cell.geometry import Tile


def test_detection_derives_center():
    d = Detection(bbox=(0, 0, 10, 20))
    assert d.center == (5.0, 10.0)
    assert d.confidence == 1.0


def test_detection_mask_reshaped():
    d = Detection(bbox=(0, 0, 4, 4), mask=[[0, 0], [4, 0], [4, 4]])
    assert d.mask.shape == (3, 2)


def test_callable_detector_coerces_tuples():
    def fn(image):
        return [(0, 0, 10, 10, 0.8), Detection(bbox=(5, 5, 15, 15))]

    det = CallableDetector(fn, name="fn")
    out = det.detect(np.zeros((20, 20, 3), np.uint8))
    assert len(out) == 2
    assert out[0].confidence == 0.8
    assert out[1].bbox == (5.0, 5.0, 15.0, 15.0)


def test_callable_detector_bad_output():
    det = CallableDetector(lambda im: [(1, 2)])
    with pytest.raises(ValueError):
        det.detect(np.zeros((5, 5, 3), np.uint8))


def test_custom_detector_subclass():
    class ConstDetector(Detector):
        name = "const"

        def detect(self, image):
            return [Detection(bbox=(1, 1, 2, 2), confidence=0.5, class_id=3, class_name="x")]

    dets = ConstDetector().detect_batch([np.zeros((4, 4, 3), np.uint8)] * 2)
    assert len(dets) == 2 and dets[0][0].class_name == "x"


def test_global_coordinate_conversion_via_builder():
    # tile read at downsample 2, origin (100, 200); a local box maps to global.
    tile = Tile(index=0, x0=100, y0=200, width=64, height=64, level=1, downsample=2.0)
    det = Detection(bbox=(10, 10, 20, 20), confidence=0.9, class_id=1, class_name="cell")
    builder = DetectionsBuilder()
    builder.add(tile, [det])
    d = builder.build()
    assert np.allclose(d.bboxes[0], [120, 220, 140, 240])  # local*2 + origin
    assert np.allclose(d.centers[0], [130, 230])
    assert d.tile_xy[0].tolist() == [100, 200]
    assert d.class_names == {1: "cell"}


def test_builder_polygon_offsets():
    tile = Tile(index=0, x0=0, y0=0, width=32, height=32, downsample=1.0)
    d1 = Detection(bbox=(0, 0, 4, 4), mask=[[0, 0], [4, 0], [4, 4], [0, 4]])
    d2 = Detection(bbox=(5, 5, 9, 9))  # no mask
    builder = DetectionsBuilder()
    builder.add(tile, [d1, d2])
    dets = builder.build()
    assert dets.polygon(0).shape == (4, 2)
    assert dets.polygon(1).shape == (0, 2)
    assert dets.has_masks


def test_otsu_nuclei_detector_finds_blob():
    img = np.full((128, 128, 3), 245, np.uint8)
    yy, xx = np.ogrid[:128, :128]
    img[(xx - 64) ** 2 + (yy - 64) ** 2 <= 20 * 20] = (110, 40, 140)
    dets = OtsuNucleiDetector(min_area=100).detect(img)
    assert len(dets) >= 1
    # the detected centre should be near the true blob centre (64, 64)
    cx, cy = dets[0].center
    assert abs(cx - 64) < 6 and abs(cy - 64) < 6
