"""``open_slide`` — the extensible entry point for opening any slide.

Resolution is registry-driven: each rule is a ``(predicate, factory)`` pair, tried
in registration order (most-recently registered first), with an OpenSlide fallback.
Third parties can teach smear2cell about a new format without touching the package::

    from smear2cell.io import register_reader

    register_reader(lambda p: p.suffix == ".ndpi2", MyNdpi2Reader)
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from ..exceptions import UnsupportedSlideError
from .base import SlideReader
from .deepzoom_reader import DeepZoomReader

Predicate = Callable[[Path], bool]
ReaderFactory = Callable[[Path], SlideReader]

# Rules are consulted in reverse insertion order, so later registrations win.
_RULES: list[tuple[Predicate, ReaderFactory]] = []


def register_reader(predicate: Predicate, factory: ReaderFactory) -> None:
    """Register a reader. ``predicate(path)`` selects it; ``factory(path)`` builds it."""
    _RULES.append((predicate, factory))


def _is_dzi(path: Path) -> bool:
    if path.suffix.lower() == ".dzi":
        return True
    return path.is_dir() and any(path.glob("*.dzi"))


def _open_dzi(path: Path) -> SlideReader:
    if path.is_dir():
        path = sorted(path.glob("*.dzi"))[0]
    return DeepZoomReader(path)


def _is_plain_image(path: Path) -> bool:
    from .image_reader import IMAGE_SUFFIXES

    return path.suffix.lower() in IMAGE_SUFFIXES


def _open_plain_image(path: Path) -> SlideReader:
    from .image_reader import ImageSlideReader

    return ImageSlideReader(path)


def _is_dicom(path: Path) -> bool:
    """A single ``.dcm`` file, or a directory holding a DICOM series."""
    if path.suffix.lower() == ".dcm":
        return True
    return path.is_dir() and any(path.glob("*.dcm"))


def _open_dicom(path: Path) -> SlideReader:
    """Open a DICOM whole-slide **series** as one slide.

    A DICOM WSI is a *set* of files in one folder (full-resolution image + downsampled
    pyramid levels + label/overview/thumbnail), all sharing a SeriesInstanceUID.
    OpenSlide assembles the whole series when handed **any one** instance file, so we
    pass a single representative and name the slide after its series folder (not the
    per-file name) — otherwise every file in the folder would open to the same slide.
    """
    from .openslide_reader import OpenSlideReader

    if path.is_dir():
        files = sorted(path.glob("*.dcm"))
        if not files:
            raise UnsupportedSlideError(f"no .dcm files in {path}")
        # Any instance opens the full series; pick the largest (the level-0 image).
        representative = max(files, key=lambda p: p.stat().st_size)
        slide_id = path.name
    else:
        representative = path
        slide_id = path.parent.name  # the series lives in the parent folder

    reader = OpenSlideReader(representative)
    reader.slide_id = slide_id
    return reader


def _is_czi(path: Path) -> bool:
    return path.suffix.lower() == ".czi"


def _open_czi(path: Path) -> SlideReader:
    from .czi_reader import CziSlideReader

    return CziSlideReader(path)


register_reader(_is_dzi, _open_dzi)
register_reader(_is_plain_image, _open_plain_image)
register_reader(_is_dicom, _open_dicom)
register_reader(_is_czi, _open_czi)


def slide_name(path: str | Path) -> str:
    """Output name for a slide: the file stem, or the full folder name for a DICOM series.

    Series folders are often UIDs (``SM_1.2.826...``) whose dotted tail ``Path.stem``
    would strip, collapsing different slides to one name.
    """
    path = Path(path)
    return path.name if path.is_dir() else path.stem


def open_slide(path: str | Path) -> SlideReader:
    """Open ``path`` with the appropriate :class:`SlideReader`.

    Deep Zoom descriptors/folders use :class:`DeepZoomReader`; any custom rule
    registered via :func:`register_reader` is honoured next; everything else falls
    back to OpenSlide. Raises :class:`UnsupportedSlideError` if the path is missing.
    """
    path = Path(path)
    if not path.exists():
        raise UnsupportedSlideError(f"slide path does not exist: {path}")

    for predicate, factory in reversed(_RULES):
        try:
            matched = predicate(path)
        except Exception:  # noqa: BLE001 - a bad predicate must not break resolution
            matched = False
        if matched:
            return factory(path)

    # Fallback: let OpenSlide try. Imported lazily so the package works without it.
    from .openslide_reader import OpenSlideReader

    try:
        return OpenSlideReader(path)
    except Exception:  # noqa: BLE001
        # Plain (strip-based / non-pyramidal) TIFFs that OpenSlide can't decode are
        # still readable by Pillow — load the whole image as a one-level slide.
        if path.suffix.lower() in (".tif", ".tiff"):
            from .image_reader import ImageSlideReader

            return ImageSlideReader(path)
        raise
