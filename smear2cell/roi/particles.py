"""Marrow-particle (spicule) detection and particle-centred tile scoring.

In bone-marrow aspirates the most informative fields lie around marrow particles: the
cellular rim around each particle and the trail of cells it leaves behind as it is spread
(towards the start of the smear). Squash preparations put the particles in the middle of
the smear rather than near the feathered end, so a position-based score misses them.

Detection (on the slide thumbnail, ~25 µm/px): a particle is a compact cluster of pixels
that is (1) dark — summed optical density >= ``abs_od``; (2) darker than the surrounding
smear by ``contrast`` (local mean over ~``bg_mm``); (3) stain-coloured — black ink and the
grey thick start of a smear are rejected by a colourfulness test; (4) at least
``min_area_mm2``, and not a band spanning the smear. Holes (fat vacuoles) are filled.

Scoring: every smear tile gets a proximity to the nearest particle edge that is zero on the
particle (too thick), peaks ``peak_mm`` outside it and fades within ~1.5 mm, boosted on the
side facing the smear start (the particle's trail).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..exceptions import MissingDependencyError
from .features import optical_density, white_point


def _ndi():
    try:
        from scipy import ndimage

        return ndimage
    except ImportError as exc:  # pragma: no cover
        raise MissingDependencyError("scipy", "particle mode", extra="spatial") from exc


@dataclass
class Particles:
    mask: np.ndarray        # (H, W) bool at thumbnail resolution
    areas_mm2: list[float]
    um_per_px: float        # thumbnail pixel size

    @property
    def total_mm2(self) -> float:
        return float(sum(self.areas_mm2))


def detect_particles(
    thumb: np.ndarray,
    um_per_px: float,
    *,
    abs_od: float = 1.5,
    contrast: float = 0.5,
    bg_mm: float = 2.0,
    min_colour: float = 0.2,
    min_area_mm2: float = 0.04,
    max_band_frac: float = 0.5,
) -> Particles:
    """Find marrow particles on an RGB thumbnail with ``um_per_px`` µm per pixel."""
    from .selector import _box_mean

    ndi = _ndi()
    od = optical_density(thumb, white_point(thumb))
    ods = od.sum(-1)
    colour = od.std(-1) / np.maximum(od.mean(-1), 1e-6)  # ~0 for black ink / grey bands
    smear = ods > 0.1
    r = max(1, int(round(bg_mm * 1000 / um_per_px / 2)))
    local = _box_mean(np.where(smear, ods, 0.0), r) / np.maximum(_box_mean(smear.astype(float), r), 1e-6)
    cand = (ods >= abs_od) & (colour >= min_colour) & (ods >= local + contrast)
    cand = ndi.binary_opening(cand, iterations=1)
    lab, _ = ndi.label(cand)
    mask = np.zeros_like(cand)
    px_mm2 = (um_per_px / 1000.0) ** 2
    smear_width = int(smear.any(0).sum())
    areas: list[float] = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        comp = lab[sl] == i
        area = float(comp.sum() * px_mm2)
        h, w = comp.shape
        if area < min_area_mm2 or (w > max_band_frac * smear_width and h < 0.25 * w):
            continue
        mask[sl] |= ndi.binary_fill_holes(comp)
        areas.append(area)
    return Particles(mask=mask, areas_mm2=areas, um_per_px=um_per_px)


def particle_proximity(
    particles: Particles,
    grid_shape: tuple[int, int],
    cell: int,
    scale_x: float,
    scale_y: float,
    start_dir: tuple[int, int],
    *,
    peak_mm: float = 0.3,
    trail_weight: float = 1.0,
) -> np.ndarray:
    """Per-cell particle proximity (0 on particles, 1 at ``peak_mm``), trail-weighted."""
    ndi = _ndi()
    mask = particles.mask
    h, w = mask.shape
    dist, (iy, ix) = ndi.distance_transform_edt(~mask, return_indices=True)
    ny, nx = grid_shape
    cy = np.clip(((np.arange(ny) + 0.5) * cell * scale_y).astype(int), 0, h - 1)
    cx = np.clip(((np.arange(nx) + 0.5) * cell * scale_x).astype(int), 0, w - 1)
    d_mm = dist[np.ix_(cy, cx)] * particles.um_per_px / 1000.0
    inside = mask[np.ix_(cy, cx)]
    x = d_mm / peak_mm
    prox = np.where(inside, 0.0, x * np.exp(1.0 - x))
    # trail: the cell lies on the start side of its nearest particle
    vy = cy[:, None] - iy[np.ix_(cy, cx)]
    vx = cx[None, :] - ix[np.ix_(cy, cx)]
    cos = (vy * start_dir[0] + vx * start_dir[1]) / np.maximum(np.hypot(vy, vx), 1e-6)
    return prox * (1.0 + trail_weight * np.clip(cos, 0.0, 1.0))
