"""Coarse per-tile stain features for region-of-interest scoring.

The slide is divided into a regular grid of *cells* (one cell per detection tile
stride). Each cell is summarised from an ``n x n`` analysis patch read at the coarsest
pyramid level that still resolves it (or full resolution, box-downsampled, on
single-level slides), in chunks of many cells per read. Only cells that show any stain
on the thumbnail are read.

Per cell we keep the mean optical density (OD, a stain-amount / smear-thickness
proxy), its per-channel split (stain colour, to reject labels and pen marks) and the
fraction of near-white pixels.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from PIL import Image

from ..io.base import SlideReader, Thumbnail


@dataclass
class CellGrid:
    """Per-cell features on a regular level-0 grid (``cell`` px per side)."""

    cell: int
    od: np.ndarray        # (ny, nx) mean optical density; NaN where not read
    od_rgb: np.ndarray    # (ny, nx, 3) mean OD per channel
    bg_frac: np.ndarray   # (ny, nx) fraction of near-white pixels
    stained: np.ndarray   # (ny, nx) fraction of the cell showing stain on the thumbnail

    @property
    def shape(self) -> tuple[int, int]:
        return self.od.shape


def white_point(image: np.ndarray) -> np.ndarray:
    """Per-channel background (glass) level from the brightest thumbnail pixels."""
    flat = image.reshape(-1, 3).astype(np.float32)
    lum = flat.mean(1)
    sel = flat[lum >= np.percentile(lum, 97)]
    return np.clip(np.median(sel, axis=0), 180, 255)


def optical_density(rgb: np.ndarray, white: np.ndarray) -> np.ndarray:
    od = -np.log10(np.clip(rgb.astype(np.float32), 1, None) / white)
    return np.clip(od, 0, 3)


def _block_fraction(mask: np.ndarray, ny: int, nx: int, sy: float, sx: float, cell: int):
    """Mean of ``mask`` over each cell's footprint on the thumbnail (integral image)."""
    h, w = mask.shape
    integ = np.zeros((h + 1, w + 1), np.float64)
    integ[1:, 1:] = mask.astype(np.float64).cumsum(0).cumsum(1)
    ys = np.clip(np.round(np.arange(ny + 1) * cell * sy).astype(int), 0, h)
    xs = np.clip(np.round(np.arange(nx + 1) * cell * sx).astype(int), 0, w)
    y0, y1 = ys[:-1, None], np.maximum(ys[1:, None], ys[:-1, None] + 1).clip(max=h)
    x0, x1 = xs[None, :-1], np.maximum(xs[None, 1:], xs[None, :-1] + 1).clip(max=w)
    y0 = np.minimum(y0, y1 - 1)
    x0 = np.minimum(x0, x1 - 1)
    total = integ[y1, x1] - integ[y0, x1] - integ[y1, x0] + integ[y0, x0]
    return (total / ((y1 - y0) * (x1 - x0))).astype(np.float32)


def compute_cell_grid(
    reader: SlideReader,
    cell: int,
    thumbnail: Thumbnail,
    *,
    n: int = 64,
    chunk_cells: int = 16,
    num_workers: int = 8,
) -> CellGrid:
    """Read the slide at coarse resolution and summarise every stained cell."""
    g = reader.geometry
    nx, ny = max(1, g.width // cell), max(1, g.height // cell)
    white = white_point(thumbnail.image)
    stained = _block_fraction(
        optical_density(thumbnail.image, white).sum(-1) > 0.1,
        ny, nx, thumbnail.scale_y, thumbnail.scale_x, cell,
    )

    target_ds = cell / n
    level = max(i for i, d in enumerate(g.level_downsamples) if d <= target_ds * 1.01)
    lds = float(g.level_downsamples[level])

    od = np.full((ny, nx), np.nan, np.float32)
    od_rgb = np.full((ny, nx, 3), np.nan, np.float32)
    bg = np.full((ny, nx), np.nan, np.float32)
    jobs = []
    for cy in range(0, ny, chunk_cells):
        for cx in range(0, nx, chunk_cells):
            ty, tx = min(chunk_cells, ny - cy), min(chunk_cells, nx - cx)
            if (stained[cy:cy + ty, cx:cx + tx] > 0.02).any():
                jobs.append((cy, cx, ty, tx))

    def _read(job):
        cy, cx, ty, tx = job
        rw = int(math.ceil(tx * cell / lds))
        rh = int(math.ceil(ty * cell / lds))
        rw = min(rw, g.level_dimensions[level][0] - int(cx * cell / lds))
        rh = min(rh, g.level_dimensions[level][1] - int(cy * cell / lds))
        arr = reader.read_region((cx * cell, cy * cell), level, (max(1, rw), max(1, rh)))
        arr = np.asarray(Image.fromarray(arr).resize((tx * n, ty * n), Image.BOX))
        o = optical_density(arr, white)
        blocks = o.reshape(ty, n, tx, n, 3)
        ods = blocks.sum(-1)
        return job, ods.mean((1, 3)), blocks.mean((1, 3)), (ods < 0.1).mean((1, 3))

    with ThreadPoolExecutor(max_workers=max(1, num_workers)) as ex:
        for (cy, cx, ty, tx), m, mrgb, b in ex.map(_read, jobs):
            od[cy:cy + ty, cx:cx + tx] = m
            od_rgb[cy:cy + ty, cx:cx + tx] = mrgb
            bg[cy:cy + ty, cx:cx + tx] = b
    return CellGrid(cell=cell, od=od, od_rgb=od_rgb, bg_frac=bg, stained=stained)
