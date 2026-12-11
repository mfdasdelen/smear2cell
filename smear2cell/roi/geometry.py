"""Smear geometry: where along the smear each cell lies.

A wedge smear is spread along the glass's long axis. It starts thick (dark, overlapping
cells) and thins out towards a *feathered end* that breaks up into finger-like streaks.
The best fields for cell morphology lie towards that end, but not at the very end.

The axis is the glass long axis. The direction (which end is the start) is decided by
two cues:

* **shape** — tissue coverage fades out gradually at the feathered end (streaks) but
  stops abruptly at the start;
* **density** — the start is thicker, so its stain density is higher.

The shape cue is used when the fade asymmetry is clear, the density cue otherwise.
Every cell then gets ``t`` in [0, 1]: 0 at the start, 1 at the feathered end.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SmearGeometry:
    t: np.ndarray        # (ny, nx) position along the smear, 0 = start, 1 = feathered end
    vertical: bool       # smear runs along image rows (True) or columns (False)
    reversed: bool       # start lies at the high-index end of the axis
    cue: str             # which cue decided the direction: "shape" or "density"


def _fade_lengths(cov: np.ndarray) -> tuple[float, float, int]:
    """Length of the coverage fade-out at the low and high end of a 1-D profile."""
    idx = np.nonzero(cov > 0.02)[0]
    lo, hi = idx.min(), idx.max()
    c = np.convolve(cov[lo:hi + 1], np.ones(5) / 5, mode="same")
    n = len(c)
    peak = c.max()
    above = np.nonzero(c >= 0.8 * peak)[0]
    first, last = above.min(), above.max()
    low = c[:first] < 0.1 * peak
    high = c[last:] < 0.1 * peak
    fade_lo = first - (np.nonzero(low)[0].max() if low.any() else 0)
    fade_hi = np.nonzero(high)[0].min() if high.any() else n - last
    return float(fade_lo), float(fade_hi), n


def smear_geometry(tissue: np.ndarray, od: np.ndarray, *, vertical: bool) -> SmearGeometry:
    """Estimate the smear direction and each cell's position ``t`` along it."""
    ny, nx = tissue.shape
    # 1-D profiles along the smear axis: coverage and median stain density per position
    rows_t = tissue if vertical else tissue.T
    rows_od = od if vertical else od.T
    cov = rows_t.mean(1)
    with np.errstate(all="ignore"):
        odp = np.array([np.nanmedian(o[r]) if r.any() else np.nan for r, o in zip(rows_t, rows_od, strict=True)])

    fade_lo, fade_hi, n = _fade_lengths(cov)
    gap = (fade_hi - fade_lo) / max(n, 1)
    idx = np.nonzero(cov > 0.02)[0]
    seg = odp[idx.min(): idx.max() + 1]
    ok = np.isfinite(seg)
    slope = np.corrcoef(np.arange(len(seg))[ok], seg[ok])[0, 1] if ok.sum() > 2 else 0.0
    if abs(gap) > 0.05:
        end_high, cue = gap > 0, "shape"         # longer fade = feathered end
    else:
        end_high, cue = not (slope > 0), "density"  # density falls towards the end

    S = (np.mgrid[0:ny, 0:nx][0] if vertical else np.mgrid[0:ny, 0:nx][1]).astype(np.float64)
    if not end_high:
        S = S.max() - S
    s_t = S[tissue]
    lo, hi = np.percentile(s_t, [2, 98]) if s_t.size else (0.0, 1.0)
    t = (S - lo) / max(hi - lo, 1.0)
    return SmearGeometry(t=t, vertical=vertical, reversed=not end_high, cue=cue)
