"""Zeiss CZI reader (brightfield mosaic scans) via aicspylibczi / libCZI.

OpenSlide recognises the CZI container but cannot decode its JPEG-XR-compressed
tiles, so CZI slides need a dedicated backend. :class:`CziSlideReader` wraps
``aicspylibczi`` (which bundles libCZI and decodes JPEG XR) and presents a Zeiss
**mosaic** brightfield scan through the standard :class:`SlideReader` interface:

* the stitched mosaic bounding box becomes level 0 (its origin can be non-zero /
  negative in CZI coordinates, which is handled transparently);
* pyramid levels are synthesised from libCZI's ``scale_factor`` (1, ½, ¼, …), giving
  cheap thumbnails and coarse-magnification QC without reading the whole slide;
* areas of the bounding box with no acquired tile (the corners of a round cytospin,
  say) are padded **white**, so tissue detection isn't fooled by black gaps;
* ``bgr24`` pixels are returned as RGB uint8.

Only brightfield (BGR) mosaics are supported; a fluorescence CZI (multi-channel
grayscale) does not map onto a stain-trained RGB pipeline and raises a clear error.
Reads use one CZI handle per thread, so the pipeline's prefetch pool stays safe and
parallel.
"""

from __future__ import annotations

import threading
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from ..exceptions import MissingDependencyError, SlideReadError
from ..geometry import SlideGeometry
from ..logging_utils import get_logger
from .base import SlideReader

_log = get_logger("io.czi")


def _import_czi():
    try:
        from aicspylibczi import CziFile

        return CziFile
    except ImportError as exc:  # pragma: no cover - exercised only without the dep
        raise MissingDependencyError(
            "aicspylibczi", "Reading Zeiss CZI slides", extra="czi"
        ) from exc


class CziSlideReader(SlideReader):
    """Reader for a brightfield Zeiss CZI **mosaic** scan."""

    def __init__(
        self,
        path: str | Path,
        *,
        min_level_size: int = 1024,
        max_levels: int = 8,
        pad_value: tuple[int, int, int] = (255, 255, 255),
    ) -> None:
        czi_cls = _import_czi()
        self.path = Path(path)
        self.slide_id = self.path.stem
        self._pad = np.asarray(pad_value, dtype=np.uint8)
        # libCZI wants the background as 0-1 floats (BGR, but white is symmetric).
        self._bg = tuple(float(c) / 255.0 for c in pad_value)

        try:
            self._czi = czi_cls(str(self.path))
        except Exception as exc:  # noqa: BLE001
            raise SlideReadError(f"could not open CZI {path}: {exc}") from exc

        if not self._czi.is_mosaic():
            raise SlideReadError(
                f"{self.path.name}: non-mosaic CZI is not supported yet (only stitched "
                "brightfield mosaic scans)."
            )
        ptype = str(getattr(self._czi, "pixel_type", "")).lower()
        if not ptype.startswith("bgr"):
            raise SlideReadError(
                f"{self.path.name}: unsupported CZI pixel type {ptype!r}; only brightfield "
                "BGR mosaics map to the RGB pipeline (fluorescence is not supported)."
            )

        bb = self._czi.get_mosaic_bounding_box()
        self._ox, self._oy = int(bb.x), int(bb.y)  # mosaic origin (may be negative)
        w0, h0 = int(bb.w), int(bb.h)

        # Pyramid levels via scale_factor: 1, 2, 4, ... while the level is big enough.
        downsamples = []
        ds = 1
        while True:
            downsamples.append(float(ds))
            if max(w0 // ds, h0 // ds) < min_level_size or len(downsamples) >= max_levels:
                break
            ds *= 2
        self._downsamples = downsamples

        mpp, objective = self._read_scaling()
        self._geometry = SlideGeometry(
            level0_size=(w0, h0),
            level_downsamples=tuple(downsamples),
            mpp_x=mpp,
            mpp_y=mpp,
            objective_power=objective,
        )
        # One CZI handle per worker thread (libCZI isn't safe to share across threads).
        self._local = threading.local()
        _log.info(
            "%s: CZI mosaic %dx%d, %d levels, mpp=%s, %sx",
            self.slide_id, w0, h0, len(downsamples), mpp, objective,
        )

    # -- metadata --------------------------------------------------------------
    def _read_scaling(self) -> tuple[float | None, float | None]:
        """Extract (microns-per-pixel, objective magnification) from CZI metadata."""
        mpp = objective = None
        try:
            meta = self._czi.meta
            root = meta if isinstance(meta, ET.Element) else ET.fromstring(str(meta))
            for dist in (e for e in root.iter() if e.tag.endswith("Distance")):
                if dist.get("Id") == "X":
                    val = dist.findtext("Value")
                    if val:
                        mpp = float(val) * 1e6  # metres -> microns
            for tag in ("NominalMagnification",):
                el = next((e for e in root.iter() if e.tag.endswith(tag)), None)
                if el is not None and el.text:
                    objective = float(el.text)
        except Exception as exc:  # noqa: BLE001 - metadata is best-effort
            _log.debug("could not parse CZI scaling metadata: %s", exc)
        return mpp, objective

    @property
    def geometry(self) -> SlideGeometry:
        return self._geometry

    # -- reading ---------------------------------------------------------------
    def _handle(self):
        h = getattr(self._local, "czi", None)
        if h is None:
            h = _import_czi()(str(self.path))
            self._local.czi = h
        return h

    def read_region(
        self, location: tuple[int, int], level: int, size: tuple[int, int]
    ) -> np.ndarray:
        if not 0 <= level < len(self._downsamples):
            raise SlideReadError(f"level {level} out of range.")
        ds = self._downsamples[level]
        w, h = int(size[0]), int(size[1])
        out = np.empty((max(h, 0), max(w, 0), 3), dtype=np.uint8)
        out[:] = self._pad
        if w <= 0 or h <= 0:
            return out

        # Region in full-resolution mosaic coordinates (offset by the mosaic origin);
        # scale_factor 1/ds produces a (w, h) output covering a (w*ds, h*ds) footprint.
        region = (
            self._ox + int(round(location[0])),
            self._oy + int(round(location[1])),
            int(round(w * ds)),
            int(round(h * ds)),
        )
        try:
            arr = self._handle().read_mosaic(
                region=region, scale_factor=1.0 / ds, background_color=self._bg, C=0
            )
        except Exception as exc:  # noqa: BLE001
            raise SlideReadError(
                f"CZI read_mosaic failed at {region} scale {1.0/ds:.4g}: {exc}"
            ) from exc

        arr = np.asarray(arr)
        while arr.ndim > 3:  # drop leading singleton (S/C) dims -> (H, W, 3)
            arr = arr[0]
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        if arr.shape[2] == 4:
            arr = arr[:, :, :3]
        arr = arr[:, :, ::-1]  # BGR -> RGB

        # read_mosaic can be off by a pixel from scale rounding; force exact (h, w).
        hh, ww = min(h, arr.shape[0]), min(w, arr.shape[1])
        out[:hh, :ww] = arr[:hh, :ww]
        return out

    def close(self) -> None:
        try:
            self._local = threading.local()
        except Exception:  # noqa: BLE001
            pass
