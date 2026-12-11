"""OpenSlide-backed reader for standard whole-slide formats (.svs, .tiff, .mrxs, ...)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..exceptions import MissingDependencyError, SlideReadError
from ..geometry import SlideGeometry
from ..logging_utils import get_logger
from .base import SlideReader, _pil_to_rgb_array, extract_resolution_metadata

_log = get_logger("io.openslide")


def _import_openslide():
    try:
        import openslide  # noqa: F401

        return openslide
    except ImportError as exc:  # pragma: no cover - exercised only without the dep
        raise MissingDependencyError(
            "openslide-python", "Reading whole-slide images", extra="openslide"
        ) from exc


class OpenSlideReader(SlideReader):
    """Wraps :class:`openslide.OpenSlide`, returning numpy RGB and safe dimensions.

    Some generic-tiff / .zif slides store unpadded edge JPEG tiles that OpenSlide
    refuses to decode. Following the reference pipeline, the reported level-0 size
    is trimmed to a whole number of the underlying tile grid so the pipeline never
    crosses a broken edge tile.
    """

    def __init__(self, path: str | Path) -> None:
        openslide = _import_openslide()
        self._openslide = openslide
        self.path = Path(path)
        self.slide_id = self.path.stem
        try:
            self._slide = openslide.OpenSlide(str(path))
        except Exception as exc:  # openslide raises several error types
            raise SlideReadError(f"could not open slide {path}: {exc}") from exc
        self._geometry = self._build_geometry()

    def _safe_level0_size(self) -> tuple[int, int]:
        w, h = self._slide.dimensions
        props = self._slide.properties
        try:
            tw = int(props.get("openslide.level[0].tile-width", "0"))
            th = int(props.get("openslide.level[0].tile-height", "0"))
        except (TypeError, ValueError):
            tw = th = 0
        if tw > 0:
            w = (w // tw) * tw
        if th > 0:
            h = (h // th) * th
        if (w, h) != self._slide.dimensions:
            _log.info(
                "%s: trimming %s -> safe %s to avoid partial edge JPEG tiles",
                self.slide_id,
                self._slide.dimensions,
                (w, h),
            )
        return int(w), int(h)

    def _build_geometry(self) -> SlideGeometry:
        w, h = self._safe_level0_size()
        downsamples = tuple(float(d) for d in self._slide.level_downsamples)
        # Level 0's dimensions must be the *safe* (tile-aligned) size, not the raw
        # size, so full-level reads (thumbnail, tissue mask) never cross a malformed
        # trailing edge tile. Lower pyramid levels are derived from the safe level-0
        # size and their own downsample, matching how tiles are laid out.
        dims = tuple(
            (max(1, int(w / ds)), max(1, int(h / ds))) for ds in downsamples
        )
        mpp_x, mpp_y, power = extract_resolution_metadata(self._slide.properties)
        return SlideGeometry(
            level0_size=(w, h),
            level_downsamples=downsamples,
            level_dimensions=dims,
            mpp_x=mpp_x,
            mpp_y=mpp_y,
            objective_power=power,
        )

    @property
    def geometry(self) -> SlideGeometry:
        return self._geometry

    @property
    def properties(self):
        return self._slide.properties

    def read_region(
        self, location: tuple[int, int], level: int, size: tuple[int, int]
    ) -> np.ndarray:
        try:
            region = self._slide.read_region(
                (int(location[0]), int(location[1])), int(level), (int(size[0]), int(size[1]))
            )
        except (self._openslide.lowlevel.OpenSlideError, OSError) as exc:
            raise SlideReadError(
                f"read_region failed at {location} level {level} size {size}: {exc}"
            ) from exc
        return _pil_to_rgb_array(region)

    def close(self) -> None:
        try:
            self._slide.close()
        except Exception:  # noqa: BLE001 - best-effort cleanup
            pass
