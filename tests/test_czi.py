"""CZI reader — integration test on a real Zeiss brightfield mosaic.

Skips cleanly when aicspylibczi or a sample .czi is not available (the package test
suite otherwise runs entirely on synthetic slides).
"""

import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("aicspylibczi")

from smear2cell import open_slide  # noqa: E402
from smear2cell.io import CziSlideReader  # noqa: E402
from smear2cell.io.factory import _is_czi  # noqa: E402

# A real .czi is needed for the reader tests: point SMEAR2CELL_TEST_CZI_DIR at a folder
# with one, or drop one into tests/data/. Without it these tests are skipped.
_SEARCH_DIRS = [
    Path(os.environ.get("SMEAR2CELL_TEST_CZI_DIR", "/nonexistent")),
    Path(__file__).resolve().parent / "data",
]


def _find_czi() -> Path | None:
    for d in _SEARCH_DIRS:
        if d.is_dir():
            for p in sorted(d.glob("*.czi")):
                return p
    return None


CZI = _find_czi()
needs_czi = pytest.mark.skipif(CZI is None, reason="no sample .czi available")


def test_predicate_matches_czi():
    assert _is_czi(Path("x.czi")) and _is_czi(Path("X.CZI"))
    assert not _is_czi(Path("x.svs"))


@needs_czi
def test_open_slide_dispatches_to_czi_reader():
    reader = open_slide(CZI)
    assert isinstance(reader, CziSlideReader)
    g = reader.geometry
    assert g.width > 1000 and g.height > 1000
    assert g.level_count >= 1
    assert g.mpp is not None and g.mpp > 0  # CZI carries physical scaling
    reader.close()


@needs_czi
def test_read_region_shape_and_dtype():
    reader = open_slide(CZI)
    region = reader.read_region((1000, 1000), 0, (256, 256))
    assert region.shape == (256, 256, 3)
    assert region.dtype == np.uint8
    # a coarser level reads the same footprint at lower resolution
    if reader.geometry.level_count > 1:
        coarse = reader.read_region((1000, 1000), 1, (128, 128))
        assert coarse.shape == (128, 128, 3)
    reader.close()


@needs_czi
def test_thumbnail_is_cheap_and_scaled():
    reader = open_slide(CZI)
    thumb = reader.thumbnail(512)
    assert max(thumb.size) <= 512
    assert thumb.image.shape[2] == 3
    reader.close()


@needs_czi
def test_threaded_reads_are_safe():
    from concurrent.futures import ThreadPoolExecutor

    reader = open_slide(CZI)
    coords = [(x, x) for x in range(500, 4500, 500)]
    with ThreadPoolExecutor(max_workers=8) as ex:
        shapes = list(ex.map(lambda c: reader.read_region(c, 0, (256, 256)).shape, coords))
    assert all(s == (256, 256, 3) for s in shapes)
    reader.close()
