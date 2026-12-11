"""Coordinate geometry: tiles, slide metadata, and level/magnification resolution.

smear2cell keeps a single, explicit coordinate convention:

* **Global / slide coordinates** are always expressed in *level-0* (full-resolution)
  pixels. Every detection, crop centre, and tile origin stored by the package is in
  this frame, so results are comparable regardless of the level a tile was read at.
* **Local / tile coordinates** are pixels within a tile image, at the *read level's*
  resolution.

A :class:`Tile` carries everything needed to translate between the two frames. This
module is intentionally dependency-light (numpy only) so the coordinate logic can be
unit-tested without any slide backend.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .exceptions import ConfigurationError
from .logging_utils import get_logger

_log = get_logger("geometry")


@dataclass(frozen=True)
class Tile:
    """A rectangular region of a slide, plus how to read it.

    Coordinates ``x0``/``y0`` are the top-left corner in **level-0** pixels.
    ``width``/``height`` are the tile size in **read-level** pixels (i.e. the size
    of the image the QC/detector actually sees). ``downsample`` is the number of
    level-0 pixels per read-level pixel, so the tile's footprint on the full slide
    is ``width * downsample`` by ``height * downsample`` level-0 pixels.
    """

    index: int
    x0: int
    y0: int
    width: int
    height: int
    level: int = 0
    downsample: float = 1.0

    @property
    def read_location(self) -> tuple[int, int]:
        """``(x, y)`` in level-0 pixels, as expected by ``read_region``."""
        return (self.x0, self.y0)

    @property
    def read_size(self) -> tuple[int, int]:
        """``(width, height)`` in read-level pixels."""
        return (self.width, self.height)

    @property
    def footprint(self) -> tuple[int, int]:
        """``(width, height)`` of the tile on the full-resolution slide."""
        return (
            int(round(self.width * self.downsample)),
            int(round(self.height * self.downsample)),
        )

    def local_to_global(self, xy: np.ndarray) -> np.ndarray:
        """Map local (read-level) ``(...,2)`` coordinates to global level-0 coords."""
        xy = np.asarray(xy, dtype=np.float64)
        return xy * self.downsample + np.array([self.x0, self.y0], dtype=np.float64)

    def local_bbox_to_global(self, bbox: np.ndarray) -> np.ndarray:
        """Map local ``(...,4)`` ``x1,y1,x2,y2`` boxes to global level-0 coords."""
        bbox = np.asarray(bbox, dtype=np.float64)
        offset = np.array([self.x0, self.y0, self.x0, self.y0], dtype=np.float64)
        return bbox * self.downsample + offset


@dataclass(frozen=True)
class SlideGeometry:
    """Immutable snapshot of a slide's pyramid + physical resolution metadata."""

    level0_size: tuple[int, int]  # (width, height) at full resolution
    level_downsamples: tuple[float, ...] = (1.0,)
    level_dimensions: tuple[tuple[int, int], ...] = field(default=())
    mpp_x: float | None = None  # microns per pixel at level 0
    mpp_y: float | None = None
    objective_power: float | None = None  # native magnification, e.g. 40.0

    def __post_init__(self) -> None:
        if not self.level_dimensions:
            w, h = self.level0_size
            dims = tuple(
                (max(1, int(w / ds)), max(1, int(h / ds))) for ds in self.level_downsamples
            )
            object.__setattr__(self, "level_dimensions", dims)

    @property
    def width(self) -> int:
        return self.level0_size[0]

    @property
    def height(self) -> int:
        return self.level0_size[1]

    @property
    def level_count(self) -> int:
        return len(self.level_downsamples)

    @property
    def mpp(self) -> float | None:
        """Mean microns-per-pixel, or ``None`` if the slide lacks the metadata."""
        vals = [v for v in (self.mpp_x, self.mpp_y) if v]
        return float(np.mean(vals)) if vals else None

    def magnification_at_level(self, level: int) -> float | None:
        if self.objective_power is None:
            return None
        return self.objective_power / self.level_downsamples[level]

    def resolve_level(
        self, level: int | None = None, magnification: float | None = None
    ) -> tuple[int, float]:
        """Return ``(level, downsample)`` for an explicit level or target magnification.

        Exactly one of ``level`` / ``magnification`` may be given. Magnification is
        snapped to the nearest available pyramid level (WSIs rarely store arbitrary
        magnifications); a warning is logged if the match is not close.
        """
        if level is not None and magnification is not None:
            raise ConfigurationError("Specify either level or magnification, not both.")
        if level is None and magnification is None:
            return 0, float(self.level_downsamples[0])
        if level is not None:
            if not 0 <= level < self.level_count:
                raise ConfigurationError(
                    f"level {level} out of range [0, {self.level_count})."
                )
            return level, float(self.level_downsamples[level])

        # magnification path
        if self.objective_power is None:
            raise ConfigurationError(
                "Cannot resolve a target magnification: the slide does not report its "
                "objective power. Pass an explicit `level` instead."
            )
        target_ds = self.objective_power / float(magnification)
        downsamples = np.asarray(self.level_downsamples, dtype=np.float64)
        best = int(np.argmin(np.abs(downsamples - target_ds)))
        chosen_ds = float(downsamples[best])
        rel_err = abs(chosen_ds - target_ds) / target_ds
        if rel_err > 0.1:
            _log.warning(
                "Requested %.3gx (downsample %.3g) snapped to level %d "
                "(downsample %.3g, %.3gx); no closer pyramid level exists.",
                magnification,
                target_ds,
                best,
                chosen_ds,
                self.magnification_at_level(best),
            )
        return best, chosen_ds

    def microns_to_pixels(self, microns: float) -> int:
        """Convert a physical length (microns) to level-0 pixels using ``mpp``."""
        mpp = self.mpp
        if not mpp:
            raise ConfigurationError(
                "Slide has no microns-per-pixel metadata; cannot convert microns to "
                "pixels. Pass a pixel size instead."
            )
        return int(round(microns / mpp))


def tile_origins(dim: int, size: int, stride: int) -> list[int]:
    """Origins that tile ``[0, dim)`` with windows of ``size`` and step ``stride``.

    The final window is shifted inward so it stays within ``[0, dim)`` (every
    returned window is fully in-bounds and exactly ``size`` wide). Mirrors the
    edge handling used throughout the reference pipeline.
    """
    if size <= 0 or stride <= 0:
        raise ConfigurationError("tile size and stride must be positive.")
    if dim <= size:
        return [0]
    coords = list(range(0, dim - size + 1, stride))
    if coords[-1] != dim - size:
        coords.append(dim - size)
    return coords


def global_nms_cellsize(bboxes: np.ndarray) -> float:
    """Heuristic grid-cell size for spatial dedup: the largest box side."""
    if bboxes.shape[0] == 0:
        return 1.0
    w = np.clip(bboxes[:, 2] - bboxes[:, 0], 0, None)
    h = np.clip(bboxes[:, 3] - bboxes[:, 1], 0, None)
    return float(max(w.max(), h.max(), 1.0))


def centers_from_bboxes(bboxes: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Return ``(N,2)`` box centres from ``(N,4)`` ``x1,y1,x2,y2`` boxes."""
    b = np.asarray(bboxes, dtype=np.float64).reshape(-1, 4)
    cx = (b[:, 0] + b[:, 2]) * 0.5
    cy = (b[:, 1] + b[:, 3]) * 0.5
    return np.stack([cx, cy], axis=1)
