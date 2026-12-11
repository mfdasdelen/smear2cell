"""Deduplication of detections in global slide coordinates.

Overlapping tiles cause the same cell to be detected several times. Because every
detection is stored in global level-0 coordinates, deduplication is a single global
operation (not per-tile). Three strategies are provided:

* ``"greedy"`` — textbook IoU non-maximum suppression, O(N²); fine for a few
  thousand detections.
* ``"grid"`` — spatial-hash NMS, ~O(N·k) where *k* is the average neighbours per
  grid cell; the default, scales to hundreds of thousands / millions of cells.
* ``"center"`` — center-distance suppression (keep the highest-confidence detection
  within ``min_distance`` px); useful for point/segmentation detectors.

All return the indices of kept detections, highest-confidence first.

:func:`deepest_tile_keep` is an optional pre-step for overlapping tiles: it removes
the cut copies of a cell made by tiles that see it only partly, keeping the copy from
the tile that sees it whole (IoU alone cannot match a half cell to the whole one).
"""

from __future__ import annotations

import numpy as np

from .exceptions import ConfigurationError
from .geometry import centers_from_bboxes, global_nms_cellsize


def iou_nms_greedy(bboxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> np.ndarray:
    """Greedy IoU NMS. Returns kept indices sorted by score (descending)."""
    bboxes = np.asarray(bboxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if bboxes.shape[0] == 0:
        return np.zeros((0,), dtype=np.int64)
    x1, y1, x2, y2 = bboxes[:, 0], bboxes[:, 1], bboxes[:, 2], bboxes[:, 3]
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        w = np.clip(xx2 - xx1, 0, None)
        h = np.clip(yy2 - yy1, 0, None)
        inter = w * h
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0, inter / union, 0.0)
        order = rest[iou <= iou_thresh]
    return np.asarray(keep, dtype=np.int64)


def iou_nms_grid(
    bboxes: np.ndarray, scores: np.ndarray, iou_thresh: float, cell_size: float = 0.0
) -> np.ndarray:
    """Spatial-grid IoU NMS. Compares each candidate only to kept boxes nearby.

    Box centres are binned into a regular grid; a candidate (score-descending) is
    only tested against already-kept boxes in its 3×3 cell neighbourhood. The cell
    size defaults to the largest box side, so any overlapping pair lands in adjacent
    cells. Returns kept indices, highest score first.
    """
    bboxes = np.asarray(bboxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    n = bboxes.shape[0]
    if n == 0:
        return np.zeros((0,), dtype=np.int64)
    x1, y1, x2, y2 = bboxes[:, 0], bboxes[:, 1], bboxes[:, 2], bboxes[:, 3]
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    cs = float(cell_size) if cell_size > 0 else global_nms_cellsize(bboxes)
    gx = np.floor(cx / cs).astype(np.int64)
    gy = np.floor(cy / cs).astype(np.int64)

    grid: dict[tuple[int, int], list[int]] = {}
    keep: list[int] = []
    for idx in scores.argsort()[::-1]:
        i = int(idx)
        gxi, gyi = int(gx[i]), int(gy[i])
        suppressed = False
        for dy in (-1, 0, 1):
            if suppressed:
                break
            for dx in (-1, 0, 1):
                for j in grid.get((gxi + dx, gyi + dy), ()):
                    ix1 = max(x1[i], x1[j])
                    iy1 = max(y1[i], y1[j])
                    ix2 = min(x2[i], x2[j])
                    iy2 = min(y2[i], y2[j])
                    iw = ix2 - ix1
                    ih = iy2 - iy1
                    if iw <= 0 or ih <= 0:
                        continue
                    inter = iw * ih
                    union = areas[i] + areas[j] - inter
                    if union > 0 and inter / union > iou_thresh:
                        suppressed = True
                        break
                if suppressed:
                    break
        if not suppressed:
            keep.append(i)
            grid.setdefault((gxi, gyi), []).append(i)
    return np.asarray(keep, dtype=np.int64)


def center_distance_nms(
    centers: np.ndarray, scores: np.ndarray, min_distance: float
) -> np.ndarray:
    """Keep the highest-scoring detection within ``min_distance`` px of each other.

    Uses the same spatial-grid trick (cell size = ``min_distance``) so it stays
    ~O(N·k). If SciPy is installed a cKDTree is used for the neighbour queries.
    """
    centers = np.asarray(centers, dtype=np.float64).reshape(-1, 2)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    n = centers.shape[0]
    if n == 0:
        return np.zeros((0,), dtype=np.int64)
    if min_distance <= 0:
        raise ConfigurationError("min_distance must be positive.")

    order = scores.argsort()[::-1]
    d2 = min_distance * min_distance

    try:  # optional fast path
        from scipy.spatial import cKDTree

        tree = cKDTree(centers)
        neighbours = tree.query_ball_point(centers, r=min_distance)
        suppressed = np.zeros(n, dtype=bool)
        keep = []
        for i in order:
            if suppressed[i]:
                continue
            keep.append(int(i))
            for j in neighbours[i]:
                if j != i:
                    suppressed[j] = True
        return np.asarray(keep, dtype=np.int64)
    except ImportError:
        pass

    cs = float(min_distance)
    gx = np.floor(centers[:, 0] / cs).astype(np.int64)
    gy = np.floor(centers[:, 1] / cs).astype(np.int64)
    grid: dict[tuple[int, int], list[int]] = {}
    keep = []
    for idx in order:
        i = int(idx)
        gxi, gyi = int(gx[i]), int(gy[i])
        conflict = False
        for dy in (-1, 0, 1):
            if conflict:
                break
            for dx in (-1, 0, 1):
                for j in grid.get((gxi + dx, gyi + dy), ()):
                    ddx = centers[i, 0] - centers[j, 0]
                    ddy = centers[i, 1] - centers[j, 1]
                    if ddx * ddx + ddy * ddy < d2:
                        conflict = True
                        break
                if conflict:
                    break
        if not conflict:
            keep.append(i)
            grid.setdefault((gxi, gyi), []).append(i)
    return np.asarray(keep, dtype=np.int64)


def deepest_tile_keep(
    bboxes: np.ndarray,
    centers: np.ndarray,
    tile_xy: np.ndarray,
    footprint: float,
    extent: tuple[float | None, float | None] = (None, None),
    *,
    margin: float = 8.0,
    cover: float = 0.5,
) -> np.ndarray:
    """Boolean keep-mask that drops the cut copies of cells seen by overlapping tiles.

    With a tile overlap at least as large as a cell, every cell lies whole inside some
    tile, while the neighbouring tiles see it cut by their edge — and detect the cut
    piece too, which IoU NMS keeps (half a cell vs the whole one is IoU ~0.5). A
    detection's *depth* in a tile is the distance from its centre to the nearest tile
    edge that borders another tile (slide borders don't count); the tile a cell sits
    deepest in is the one that sees it whole. A detection is dropped only when both:

    * another tile containing its centre holds it more than ``margin`` px deeper, and
    * a detection from such a deeper tile covers at least ``cover`` of its box — so a
      cell the deeper tile missed is kept (cut) rather than lost.

    The decision rests on where a detection sits in its tile, never on how close it
    is to other cells, so neighbouring cells cannot remove each other; detections of
    the same tile are never compared. ``footprint`` is the tile side in level-0 px,
    ``extent`` the slide size (defaults to the tiles' extent). Tiles are those that
    produced a detection — a processed tile without any covers nothing, so the
    outcome is the same as if it were listed.
    """
    bboxes = np.asarray(bboxes, dtype=np.float64).reshape(-1, 4)
    centers = np.asarray(centers, dtype=np.float64).reshape(-1, 2)
    tile_xy = np.asarray(tile_xy, dtype=np.int64).reshape(-1, 2)
    keep = np.ones(bboxes.shape[0], dtype=bool)
    if bboxes.shape[0] == 0:
        return keep

    tiles, tile_of = np.unique(tile_xy, axis=0, return_inverse=True)
    tile_of = tile_of.reshape(-1)
    order = np.argsort(tile_of, kind="stable")
    bounds = np.searchsorted(tile_of[order], np.arange(tiles.shape[0] + 1))
    lookup = {(int(x), int(y)): k for k, (x, y) in enumerate(tiles)}
    xs, ys = np.unique(tiles[:, 0]), np.unique(tiles[:, 1])
    width = extent[0] or float(tiles[:, 0].max() + footprint)
    height = extent[1] or float(tiles[:, 1].max() + footprint)
    areas = np.clip(bboxes[:, 2] - bboxes[:, 0], 0, None) * np.clip(
        bboxes[:, 3] - bboxes[:, 1], 0, None
    )

    def depth(k: int, cx: float, cy: float) -> float:
        x0, y0 = float(tiles[k, 0]), float(tiles[k, 1])
        x1, y1 = x0 + footprint, y0 + footprint
        return min(
            cx - x0 if x0 > 0 else np.inf,
            x1 - cx if x1 < width else np.inf,
            cy - y0 if y0 > 0 else np.inf,
            y1 - cy if y1 < height else np.inf,
        )

    for i in range(bboxes.shape[0]):
        cx, cy = centers[i]
        own = depth(int(tile_of[i]), cx, cy)
        x_lo, x_hi = np.searchsorted(xs, cx - footprint, "right"), np.searchsorted(xs, cx, "right")
        y_lo, y_hi = np.searchsorted(ys, cy - footprint, "right"), np.searchsorted(ys, cy, "right")
        deeper = [
            k
            for x0 in xs[x_lo:x_hi]
            for y0 in ys[y_lo:y_hi]
            if (k := lookup.get((int(x0), int(y0)))) is not None
            and depth(k, cx, cy) > own + margin
        ]
        if not deeper or areas[i] <= 0:
            continue
        others = np.concatenate([order[bounds[k] : bounds[k + 1]] for k in deeper])
        b = bboxes[others]
        iw = np.minimum(b[:, 2], bboxes[i, 2]) - np.maximum(b[:, 0], bboxes[i, 0])
        ih = np.minimum(b[:, 3], bboxes[i, 3]) - np.maximum(b[:, 1], bboxes[i, 1])
        inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
        if (inter / areas[i] >= cover).any():
            keep[i] = False
    return keep


def deduplicate(
    bboxes: np.ndarray,
    confidences: np.ndarray,
    *,
    method: str = "grid",
    iou_thresh: float = 0.75,
    min_distance: float | None = None,
    centers: np.ndarray | None = None,
    cell_size: float = 0.0,
) -> np.ndarray:
    """Dispatch to a deduplication strategy; return indices of kept detections."""
    if method == "greedy":
        return iou_nms_greedy(bboxes, confidences, iou_thresh)
    if method == "grid":
        return iou_nms_grid(bboxes, confidences, iou_thresh, cell_size)
    if method == "center":
        if min_distance is None:
            raise ConfigurationError("method='center' requires min_distance.")
        pts = centers if centers is not None else centers_from_bboxes(bboxes)
        return center_distance_nms(pts, confidences, min_distance)
    raise ConfigurationError(f"unknown dedup method {method!r}; use greedy/grid/center.")
