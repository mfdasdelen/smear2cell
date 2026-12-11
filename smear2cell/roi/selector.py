"""Smear-aware region-of-interest selection.

Ranks every smear tile by how likely it is to lie in the region a hematologist would
read, then keeps tiles according to a *mode*:

* ``research`` — keep the best ``keep_fraction`` of the smear (default 20 %): the whole
  usable monolayer region, for as many good cells as possible.
* ``clinical`` — the best tiles first, until ``target_cells`` cells have been detected
  (default 2000 for bone marrow, 500 for peripheral blood): the golden area only.

The score multiplies four terms, each computed relative to the slide itself so that it
is independent of stain intensity and scanner:

* **position** along the smear (``t``: 0 = thick start, 1 = feathered end) — Gaussian
  around the specimen's preferred position;
* **local thinness** — percentile of the stain density smoothed over ~1.5 mm (the thin
  part of the smear);
* **tile density** — percentile of the tile's own stain density (a cellular field, not
  empty glass);
* **continuity** — tissue coverage within ~0.5 mm (avoid the gappy streaks).

Parameters were fitted on expert annotations: bone marrow on 246 pediatric aspirate
smears with expert-drawn monolayer regions of interest; peripheral blood on 93 MLL
blood smears with expert good/bad tile labels.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw

from ..exceptions import ConfigurationError
from ..geometry import Tile
from ..io.base import SlideReader, Thumbnail
from ..logging_utils import get_logger
from .features import CellGrid, compute_cell_grid
from .geometry import SmearGeometry, smear_geometry
from .particles import Particles, detect_particles, particle_proximity

_log = get_logger("roi")


@dataclass(frozen=True)
class ScoreParams:
    """Score shape: Gaussian centres/widths for position and density, continuity power."""

    pos_mu: float
    pos_sd: float
    local_mu: float
    local_sd: float
    tile_mu: float
    tile_sd: float
    cov_pow: float
    target_cells: int
    #: minimum share of a cell that must look stained on the thumbnail. Thin blood
    #: monolayers are mostly glass and look unstained at thumbnail scale, so 0 for pb.
    min_stained: float = 0.5


#: Fitted per specimen (see module docstring).
SPECIMENS: dict[str, ScoreParams] = {
    # 246 pediatric BM aspirates: narrow band just behind the feathered end.
    # Held-out mean per-slide AUC 0.886 against expert monolayer ROIs.
    "bm": ScoreParams(0.9765, 0.0886, 0.0240, 0.0826, 0.5629, 0.1965, 5.8983, 2000, 0.5),
    # 93 MLL peripheral-blood smears: broad monolayer, thinner is better, mild penalty at
    # both ends. Held-out mean per-slide AUC 0.849 against expert good/bad tile labels.
    "pb": ScoreParams(0.3676, 0.4817, -0.0439, 0.3929, -0.0714, 0.4024, 1.9007, 500, 0.0),
}


def _gauss(x, mu, sd):
    return np.exp(-0.5 * ((x - mu) / max(abs(sd), 1e-6)) ** 2)


def _box_mean(a: np.ndarray, r: int) -> np.ndarray:
    """Mean over a (2r+1)^2 window, counting only in-bounds cells (no SciPy needed)."""
    k = 2 * r + 1

    def box_sum(x):
        c = np.pad(x, ((r + 1, r), (r + 1, r))).cumsum(0).cumsum(1)
        return c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]

    return box_sum(a.astype(np.float64)) / box_sum(np.ones(a.shape, np.float64))


def _pct_rank(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.full(x.shape, np.nan)
    v = x[mask]
    out[mask] = (v.argsort().argsort() + 0.5) / max(v.size, 1)
    return out


def smear_mask(grid: CellGrid, min_stained: float = 0.5) -> np.ndarray:
    """Cells that belong to the smear: stained, read, not glass, stain-coloured."""
    od = grid.od
    m = (grid.stained >= min_stained) & np.isfinite(od) & (grid.bg_frac < 0.9) & (od > 0.05)
    if not m.any():
        return m
    u = grid.od_rgb / np.linalg.norm(grid.od_rgb, axis=-1, keepdims=True).clip(1e-6)
    ref = np.median(u[m], axis=0)
    ref /= np.linalg.norm(ref)
    return m & ((u * ref).sum(-1) > 0.95)  # drops labels, pen marks, dirt


@dataclass
class ROIMap:
    """Per-cell ROI score for one slide, plus what is needed to map tiles onto it."""

    cell: int
    score: np.ndarray            # (ny, nx); NaN outside the smear
    smear: np.ndarray            # (ny, nx) bool
    geometry: SmearGeometry
    selector: SmearROISelector
    info: dict = field(default_factory=dict)
    particles: Particles | None = None

    def tile_scores(self, tiles: list[Tile]) -> np.ndarray:
        """Score of the cell under each tile's centre (NaN when off the smear)."""
        ny, nx = self.score.shape
        out = np.full(len(tiles), np.nan)
        for i, t in enumerate(tiles):
            fw, fh = t.footprint
            cy = min(ny - 1, int((t.y0 + fh / 2) // self.cell))
            cx = min(nx - 1, int((t.x0 + fw / 2) // self.cell))
            out[i] = self.score[cy, cx]
        return out

    def rank(self, tiles: list[Tile]) -> tuple[list[Tile], list[Tile]]:
        """Smear tiles best-first, and the tiles that are not on the smear."""
        s = self.tile_scores(tiles)
        on = np.nonzero(np.isfinite(s))[0]
        order = on[np.argsort(-s[on], kind="stable")]
        off = [tiles[i] for i in np.nonzero(~np.isfinite(s))[0]]
        return [tiles[i] for i in order], off

    def select(self, tiles: list[Tile]) -> tuple[list[Tile], list[Tile]]:
        """``(kept, dropped)``: research keeps the top fraction; clinical keeps the ranking."""
        ranked, off = self.rank(tiles)
        if self.selector.mode == "clinical":
            return ranked, off
        k = max(1, int(round(self.selector.keep_fraction * len(ranked)))) if ranked else 0
        return ranked[:k], ranked[k:] + off

    def overlay(self, thumbnail: Thumbnail, selected: list[Tile] | None = None) -> np.ndarray:
        """Thumbnail with the score as a heat tint and the selected tiles outlined."""
        img = Image.fromarray(thumbnail.image).convert("RGB")
        w, h = img.size
        s = np.where(self.smear, self.score, 0.0)
        top = np.nanpercentile(s[self.smear], 99) if self.smear.any() else 1.0
        heat = np.clip(s / max(top, 1e-12), 0, 1)
        rgba = np.zeros(heat.shape + (4,), np.uint8)
        rgba[..., 0] = (255 * heat).astype(np.uint8)
        rgba[..., 1] = (120 * (1 - heat)).astype(np.uint8)
        rgba[..., 2] = (255 * (1 - heat)).astype(np.uint8)
        rgba[..., 3] = np.where(self.smear, 110, 0).astype(np.uint8)
        layer = Image.fromarray(rgba, "RGBA").resize((w, h), Image.NEAREST)
        img = Image.alpha_composite(img.convert("RGBA"), layer)
        sx, sy = thumbnail.scale_x, thumbnail.scale_y
        selected = selected or []
        if len(selected) > 300:  # a large region: tint it rather than outline every tile
            sel = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            draw = ImageDraw.Draw(sel)
            for t in selected:
                fw, fh = t.footprint
                draw.rectangle([t.x0 * sx, t.y0 * sy, (t.x0 + fw) * sx, (t.y0 + fh) * sy],
                               fill=(0, 230, 0, 110))
            img = Image.alpha_composite(img, sel)
        img = img.convert("RGB")
        if self.particles is not None and self.particles.mask.any():
            pm = Image.fromarray(self.particles.mask.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)
            pm = np.asarray(pm) > 0
            edge = pm & ~np.pad(pm, 1)[2:, 1:-1] | pm & ~np.pad(pm, 1)[:-2, 1:-1] \
                | pm & ~np.pad(pm, 1)[1:-1, 2:] | pm & ~np.pad(pm, 1)[1:-1, :-2]
            arr = np.asarray(img).copy()
            arr[edge] = (255, 210, 0)
            img = Image.fromarray(arr)
        if 0 < len(selected) <= 300:
            draw = ImageDraw.Draw(img)
            for t in selected:
                fw, fh = t.footprint
                draw.rectangle([t.x0 * sx, t.y0 * sy, (t.x0 + fw) * sx, (t.y0 + fh) * sy],
                               outline=(0, 230, 0), width=1)
        return np.asarray(img)


@dataclass
class SmearROISelector:
    """Choose the readable region of a smear (see module docstring).

    Parameters
    ----------
    mode: ``"research"`` (top ``keep_fraction`` of the smear) or ``"clinical"``
        (best tiles until ``target_cells`` cells are detected).
    specimen: ``"bm"`` (bone-marrow aspirate) or ``"pb"`` (peripheral blood).
    particles: bone-marrow aspirates with particles (spicules): rank tiles by
        closeness to detected marrow particles — the cellular rim and the trail behind each
        particle — instead of by position along the smear. Falls back to the standard
        score when the slide has under ``min_particle_mm2`` of particles. Needs SciPy.
    keep_fraction: research mode: fraction of smear tiles kept.
    target_cells: clinical mode: cells to collect; default per specimen.
    blur_rel: drop tiles whose sharpness is below this fraction of the median sharpness
        of the processed tiles (0 disables).
    assumed_mpp: µm/px used for the physical smoothing windows when the slide does not
        report its resolution.
    """

    mode: Literal["research", "clinical"] = "research"
    specimen: Literal["bm", "pb"] = "bm"
    particles: bool = False
    min_particle_mm2: float = 0.3
    keep_fraction: float = 0.20
    target_cells: int | None = None
    blur_rel: float = 0.3
    assumed_mpp: float = 0.25
    analysis_px: int = 64
    num_workers: int = 8

    def __post_init__(self) -> None:
        if self.mode not in ("research", "clinical"):
            raise ConfigurationError("mode must be 'research' or 'clinical'.")
        if self.specimen not in SPECIMENS:
            raise ConfigurationError(f"specimen must be one of {sorted(SPECIMENS)}.")
        if not 0 < self.keep_fraction <= 1:
            raise ConfigurationError("keep_fraction must be in (0, 1].")
        if self.blur_rel < 0:
            raise ConfigurationError("blur_rel must be >= 0.")

    @property
    def params(self) -> ScoreParams:
        return SPECIMENS[self.specimen]

    @property
    def target(self) -> int:
        return int(self.target_cells or self.params.target_cells)

    def describe(self) -> dict:
        return {"method": "smear_roi", **asdict(self), "params": asdict(self.params)}

    # -- scoring --------------------------------------------------------------
    def build_map(self, reader: SlideReader, cell: int, thumbnail: Thumbnail) -> ROIMap:
        """Read the slide coarsely and score every smear cell of side ``cell`` (level-0 px)."""
        g = reader.geometry
        grid = compute_cell_grid(reader, cell, thumbnail, n=self.analysis_px,
                                 num_workers=self.num_workers)
        m = smear_mask(grid, self.params.min_stained)
        if m.sum() < 10:
            _log.warning("%s: almost no smear found for ROI scoring", reader.slide_id)
            empty = np.full(m.shape, np.nan)
            geo = SmearGeometry(t=np.zeros(m.shape), vertical=True, reversed=False, cue="none")
            return ROIMap(cell, empty, m, geo, self, {"n_smear": int(m.sum())})

        mpp = g.mpp or self.assumed_mpp
        unit_mm = cell * mpp / 1000.0
        geo = smear_geometry(m, grid.od, vertical=g.height >= g.width)
        p = self.params
        tissue = m.astype(np.float64)
        r_cont = max(1, round(0.5 / unit_mm))
        r_local = max(1, round(1.5 / unit_mm))
        cov = _box_mean(tissue, r_cont)
        od_local = _box_mean(np.where(m, grid.od, 0.0), r_local) / np.maximum(
            _box_mean(tissue, r_local), 1e-6)
        score = (_gauss(geo.t, p.pos_mu, p.pos_sd)
                 * _gauss(_pct_rank(od_local, m), p.local_mu, p.local_sd)
                 * _gauss(_pct_rank(grid.od, m), p.tile_mu, p.tile_sd)
                 * np.clip(cov, 1e-3, 1) ** p.cov_pow)
        info = {"n_smear": int(m.sum()), "direction_cue": geo.cue, "reversed": geo.reversed,
                "vertical": geo.vertical, "mpp_used": mpp, "strategy": "smear"}
        found = None
        if self.particles:
            found = detect_particles(thumbnail.image, mpp / thumbnail.scale_x)
            info.update(n_particles=len(found.areas_mm2), particle_area_mm2=round(found.total_mm2, 2))
            if found.total_mm2 >= self.min_particle_mm2:
                score = self._particle_score(found, m, grid.od, cov, score, cell, thumbnail, geo)
                info["strategy"] = "particles"
            else:
                _log.info("%s: only %.2f mm2 of marrow particles; using the standard score",
                          reader.slide_id, found.total_mm2)
        score = np.where(m, score, np.nan)
        _log.info("%s: ROI map %d smear cells, direction by %s, strategy %s",
                  reader.slide_id, m.sum(), geo.cue, info["strategy"])
        return ROIMap(cell, score, m, geo, self, info, found)

    @staticmethod
    def _particle_score(found, m, od, cov, classical, cell, thumbnail, geo):
        """Particle proximity x readability; the standard score only breaks ties far away."""
        start = (-1, 0) if geo.vertical else (0, -1)       # towards the smear start
        if geo.reversed:
            start = (-start[0], -start[1])
        prox = particle_proximity(found, m.shape, cell, thumbnail.scale_x, thumbnail.scale_y, start)
        dens = _pct_rank(od, m)                              # avoid the thickest fields
        readable = np.where(dens <= 0.75, 1.0, np.exp(-0.5 * ((dens - 0.75) / 0.1) ** 2))
        readable = readable * np.clip(cov, 1e-3, 1) ** 2
        tie = classical / max(float(np.nanmax(np.where(m, classical, np.nan))), 1e-12)
        return prox * readable + 1e-3 * tie
