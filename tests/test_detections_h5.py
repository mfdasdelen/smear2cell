import numpy as np
import pytest

from smear2cell.detection.base import Detection
from smear2cell.detections import Detections, DetectionsBuilder
from smear2cell.geometry import Tile


def _sample_detections(with_masks=True):
    tile = Tile(index=0, x0=10, y0=20, width=64, height=64, downsample=1.0)
    dets = [
        Detection(bbox=(0, 0, 10, 10), confidence=0.9, class_id=0, class_name="wbc",
                  mask=[[0, 0], [10, 0], [10, 10]] if with_masks else None),
        Detection(bbox=(20, 20, 30, 30), confidence=0.5, class_id=1, class_name="rbc"),
        Detection(bbox=(40, 40, 50, 50), confidence=0.7, class_id=0, class_name="wbc"),
    ]
    b = DetectionsBuilder()
    b.add(tile, dets)
    return b.build({"slide_id": "t", "tile_size": 64})


def test_roundtrip_with_masks(tmp_path):
    dets = _sample_detections(with_masks=True)
    path = dets.save(tmp_path / "d.h5")
    loaded = Detections.load(path)
    assert len(loaded) == len(dets) == 3
    assert np.allclose(loaded.centers, dets.centers)
    assert np.allclose(loaded.bboxes, dets.bboxes)
    assert np.allclose(loaded.confidences, dets.confidences)
    assert loaded.class_names == {0: "wbc", 1: "rbc"}
    assert loaded.metadata["slide_id"] == "t"
    assert np.allclose(loaded.polygon(0), dets.polygon(0))
    assert loaded.polygon(1).shape == (0, 2)


def test_roundtrip_without_masks(tmp_path):
    dets = _sample_detections(with_masks=False)
    loaded = Detections.load(dets.save(tmp_path / "d.h5"))
    assert not loaded.has_masks
    assert loaded.poly_offsets.shape == (len(loaded) + 1,)


def test_empty_detections_roundtrip(tmp_path):
    empty = Detections.empty({"slide_id": "none"})
    assert len(empty) == 0
    loaded = Detections.load(empty.save(tmp_path / "e.h5"))
    assert len(loaded) == 0
    assert loaded.metadata["slide_id"] == "none"


def test_subset_preserves_polygons():
    dets = _sample_detections(with_masks=True)
    sub = dets[[2, 0]]
    assert len(sub) == 2
    assert np.allclose(sub.centers[0], dets.centers[2])
    assert np.allclose(sub.centers[1], dets.centers[0])
    # detection 0 had a polygon; after reordering it is now index 1
    assert sub.polygon(1).shape == (3, 2)
    assert sub.polygon(0).shape == (0, 2)


def test_boolean_mask_subset():
    dets = _sample_detections()
    mask = dets.confidences > 0.6
    kept = dets.filter(mask)
    assert len(kept) == 2
    assert np.all(kept.confidences > 0.6)


def test_concat():
    a = _sample_detections()
    b = _sample_detections()
    merged = Detections.concat([a, b])
    assert len(merged) == 6
    assert merged.polygon(3).shape == (3, 2)  # first detection of the second part


def test_to_records():
    dets = _sample_detections()
    records = list(dets.to_records())
    assert len(records) == 3
    r = records[0]
    assert set(["slide_id", "x", "y", "confidence", "class", "tile_x", "tile_y"]).issubset(r)
    assert r["class"] == "wbc"
    assert r["tile_x"] == 10 and r["tile_y"] == 20


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        Detections(
            centers=np.zeros((2, 2), np.float32),
            bboxes=np.zeros((1, 4), np.float32),
            confidences=np.zeros((2,), np.float32),
            class_ids=np.zeros((2,), np.int32),
            tile_xy=np.zeros((2, 2), np.int32),
        )


def _bitmask_detections():
    rng = np.random.default_rng(0)
    m0 = rng.random((5, 7)) > 0.5
    m2 = rng.random((9, 4)) > 0.5
    tile = Tile(index=0, x0=10, y0=20, width=64, height=64, downsample=1.0)
    dets = [
        Detection(bbox=(3, 4, 10, 9), bitmask=m0, bitmask_xy=(3, 4)),
        Detection(bbox=(20, 20, 30, 30)),                       # no mask
        Detection(bbox=(40, 40, 44, 49), bitmask=m2, bitmask_xy=(40, 40)),
    ]
    b = DetectionsBuilder()
    b.add(tile, dets)
    return b.build({"slide_id": "t", "tile_size": 64}), m0, m2


def test_bitmasks_roundtrip_in_global_coordinates(tmp_path):
    dets, m0, m2 = _bitmask_detections()
    assert dets.has_bitmasks
    loaded = Detections.load(dets.save(tmp_path / "d.h5"))
    mask, origin = loaded.bitmask(0)
    assert np.array_equal(mask, m0) and origin == (13, 24)    # tile offset added
    assert loaded.bitmask(1)[0].shape == (0, 0)
    mask, origin = loaded.bitmask(2)
    assert np.array_equal(mask, m2) and origin == (50, 60)
    assert (loaded.cell_ids == -1).all()


def test_bitmasks_follow_subset_and_concat():
    dets, m0, m2 = _bitmask_detections()
    sub = dets[[2, 0]]
    assert np.array_equal(sub.bitmask(0)[0], m2) and np.array_equal(sub.bitmask(1)[0], m0)
    both = Detections.concat([dets, sub])
    assert len(both) == 5
    assert np.array_equal(both.bitmask(3)[0], m2) and np.array_equal(both.bitmask(4)[0], m0)
    assert both.bitmask(1)[0].shape == (0, 0)


def test_older_files_without_bitmasks_still_load(tmp_path):
    import h5py

    path = _bitmask_detections()[0].save(tmp_path / "d.h5")
    with h5py.File(path, "a") as f:
        for name in ("mask_bits", "mask_offsets", "mask_rects", "cell_ids"):
            del f["detections"][name]
    loaded = Detections.load(path)
    assert not loaded.has_bitmasks and (loaded.cell_ids == -1).all()
