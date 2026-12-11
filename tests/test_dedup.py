import numpy as np
import pytest

from smear2cell.dedup import (
    center_distance_nms,
    deduplicate,
    deepest_tile_keep,
    iou_nms_greedy,
    iou_nms_grid,
)
from smear2cell.exceptions import ConfigurationError


def test_nms_removes_duplicate():
    # two nearly-identical boxes + one far away
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [100, 100, 110, 110]], dtype=float)
    scores = np.array([0.9, 0.8, 0.7])
    keep = iou_nms_greedy(boxes, scores, iou_thresh=0.5)
    assert sorted(keep.tolist()) == [0, 2]  # box 1 suppressed by box 0
    assert keep[0] == 0  # highest score kept first


def test_greedy_and_grid_agree():
    rng = np.random.default_rng(1)
    xy = rng.uniform(0, 500, (300, 2))
    boxes = np.hstack([xy, xy + rng.uniform(8, 12, (300, 2))])
    scores = rng.uniform(0, 1, 300)
    g = set(iou_nms_greedy(boxes, scores, 0.5).tolist())
    grid = set(iou_nms_grid(boxes, scores, 0.5).tolist())
    assert g == grid


def test_center_distance_nms():
    centers = np.array([[0, 0], [5, 0], [100, 100]], dtype=float)
    scores = np.array([1.0, 0.5, 0.9])
    keep = center_distance_nms(centers, scores, min_distance=10)
    assert sorted(keep.tolist()) == [0, 2]


def test_deduplicate_dispatch():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=float)
    scores = np.array([0.9, 0.8])
    assert len(deduplicate(boxes, scores, method="greedy", iou_thresh=0.5)) == 1
    assert len(deduplicate(boxes, scores, method="grid", iou_thresh=0.5)) == 1
    assert len(deduplicate(boxes, scores, method="center", min_distance=20)) == 1


def test_deduplicate_empty():
    empty = np.zeros((0, 4))
    assert deduplicate(empty, np.zeros((0,)), method="grid").size == 0
    assert deduplicate(empty, np.zeros((0,)), method="greedy").size == 0


def test_deduplicate_errors():
    boxes = np.array([[0, 0, 10, 10]], dtype=float)
    with pytest.raises(ConfigurationError):
        deduplicate(boxes, np.array([1.0]), method="center")  # no min_distance
    with pytest.raises(ConfigurationError):
        deduplicate(boxes, np.array([1.0]), method="unknown")


def test_no_overlap_keeps_all():
    boxes = np.array([[0, 0, 10, 10], [50, 50, 60, 60], [200, 0, 210, 10]], dtype=float)
    scores = np.array([0.5, 0.6, 0.7])
    keep = iou_nms_grid(boxes, scores, 0.5)
    assert len(keep) == 3


# Two tiles of 128 px overlapping by 64: T at x0=0, U at x0=64, on a 192x128 slide.
_TILES = {"T": (0, 0), "U": (64, 0)}


def _keep(boxes):
    """boxes: list of (tile, (x1, y1, x2, y2)) -> deepest_tile_keep mask."""
    b = np.array([bb for _, bb in boxes], dtype=np.float64)
    c = np.c_[(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2]
    t = np.array([_TILES[k] for k, _ in boxes])
    return deepest_tile_keep(b, c, t, 128, (192, 128))


def test_deepest_tile_drops_cut_copy_of_a_whole_cell():
    # T sees the cell whole; U sees only the part right of its edge at x=64.
    keep = _keep([("T", (40, 40, 90, 80)), ("U", (64, 40, 90, 80))])
    assert keep.tolist() == [True, False]


def test_deepest_tile_keeps_cut_copy_when_deeper_tile_missed_the_cell():
    # Only U detected it (cut); T, where it would be whole, has a different cell elsewhere.
    keep = _keep([("T", (5, 5, 30, 30)), ("U", (64, 40, 90, 80))])
    assert keep.all()


def test_deepest_tile_never_drops_touching_neighbours():
    # Touching cells in one tile are never compared; a cell next to (not inside) a
    # deeper tile's cell is kept.
    keep = _keep([
        ("T", (10, 60, 40, 90)), ("T", (38, 60, 70, 90)),   # same tile, overlapping
        ("T", (40, 5, 70, 35)), ("U", (66, 5, 100, 35)),    # B is cut in U, A only grazes it
    ])
    assert keep.all()


def test_deepest_tile_ignores_slide_borders_and_single_tiles():
    # One tile: nothing to compare against, everything kept (edges are slide borders).
    b = np.array([[0, 0, 20, 20], [100, 100, 128, 128]], dtype=np.float64)
    c = np.c_[(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2]
    assert deepest_tile_keep(b, c, np.zeros((2, 2)), 128, (128, 128)).all()
    assert deepest_tile_keep(np.zeros((0, 4)), np.zeros((0, 2)), np.zeros((0, 2)), 128).shape == (0,)
