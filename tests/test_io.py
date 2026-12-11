import types

import numpy as np
import pytest
from PIL import Image

from smear2cell import ArraySlideReader, open_slide, register_reader
from smear2cell.exceptions import UnsupportedSlideError
from smear2cell.io import openslide_reader
from smear2cell.io.base import SlideReader


def test_array_reader_read_region_inbounds():
    img = np.arange(100 * 120 * 3, dtype=np.uint8).reshape(100, 120, 3)
    reader = ArraySlideReader(img)
    region = reader.read_region((10, 5), 0, (20, 15))
    assert region.shape == (15, 20, 3)
    assert np.array_equal(region, img[5:20, 10:30])


def test_array_reader_out_of_bounds_pads_white():
    img = np.zeros((50, 50, 3), np.uint8)
    reader = ArraySlideReader(img, pad_value=(255, 255, 255))
    region = reader.read_region((40, 40), 0, (30, 30))  # partly off the slide
    assert region.shape == (30, 30, 3)
    # bottom-right corner is padding
    assert np.array_equal(region[-1, -1], [255, 255, 255])
    # top-left of the read is real (zeros)
    assert np.array_equal(region[0, 0], [0, 0, 0])


def test_array_reader_negative_location_pads():
    img = np.full((50, 50, 3), 7, np.uint8)
    reader = ArraySlideReader(img)
    region = reader.read_region((-10, -10), 0, (20, 20))
    assert np.array_equal(region[0, 0], [255, 255, 255])
    assert np.array_equal(region[-1, -1], [7, 7, 7])


def test_grayscale_and_rgba_inputs():
    gray = np.full((10, 10), 100, np.uint8)
    assert ArraySlideReader(gray).read_region((0, 0), 0, (10, 10)).shape == (10, 10, 3)
    rgba = np.full((10, 10, 4), 100, np.uint8)
    assert ArraySlideReader(rgba).geometry.level0_size == (10, 10)


def test_multi_level_reader():
    l0 = np.zeros((400, 400, 3), np.uint8)
    l1 = np.zeros((100, 100, 3), np.uint8)
    reader = ArraySlideReader.from_levels([l0, l1], downsamples=[1.0, 4.0])
    assert reader.geometry.level_count == 2
    assert reader.geometry.level_downsamples == (1.0, 4.0)
    # reading at level 1: location is level-0, size is level-1 pixels
    region = reader.read_region((0, 0), 1, (50, 50))
    assert region.shape == (50, 50, 3)


def test_thumbnail_scale_and_size():
    img = np.random.default_rng(0).integers(0, 255, (800, 1000, 3), dtype=np.uint8)
    reader = ArraySlideReader(img)
    thumb = reader.thumbnail(max_size=200)
    assert max(thumb.size) <= 200
    assert thumb.scale_x == pytest.approx(thumb.image.shape[1] / 1000)
    assert thumb.scale_y == pytest.approx(thumb.image.shape[0] / 800)


def test_context_manager_and_repr():
    with ArraySlideReader(np.zeros((10, 10, 3), np.uint8)) as reader:
        assert "ArraySlideReader" in repr(reader)


def test_open_slide_missing_path():
    with pytest.raises(UnsupportedSlideError):
        open_slide("/nonexistent/slide.svs")


def test_register_custom_reader(tmp_path):
    marker = tmp_path / "custom.foo"
    marker.write_bytes(b"x")

    class FooReader(ArraySlideReader):
        pass

    def factory(path):
        return FooReader(np.zeros((8, 8, 3), np.uint8), slide_id=path.stem)

    register_reader(lambda p: p.suffix == ".foo", factory)
    reader = open_slide(marker)
    assert isinstance(reader, FooReader)
    assert isinstance(reader, SlideReader)


# --- OpenSlideReader against a fake backend (no real WSI, no OpenSlide install) -----

class _FakeLowlevelError(Exception):
    pass


class _FakeOpenSlide:
    """Minimal stand-in for openslide.OpenSlide with a malformed trailing edge tile.

    Raw width 15387 is *not* a multiple of the 256-px tile grid; a read that crosses
    the trailing partial column (x >= 15360) raises, mimicking the real .zif failure.
    """

    def __init__(self, path):
        self.dimensions = (15387, 14848)
        self.level_downsamples = (1.0, 4.0)
        self.level_dimensions = ((15387, 14848), (3846, 3712))
        self.properties = {
            "openslide.level[0].tile-width": "256",
            "openslide.level[0].tile-height": "256",
            "openslide.mpp-x": "0.25",
            "openslide.mpp-y": "0.25",
            "openslide.objective-power": "40",
        }
        self.closed = False

    def read_region(self, location, level, size):
        x, y = location
        w, h = size
        # crossing the malformed trailing edge tile at level 0 fails, like the real slide
        if level == 0 and x + w > 15360:
            raise _FakeLowlevelError("Dimensional mismatch reading JPEG")
        return Image.new("RGBA", (w, h), (200, 150, 180, 255))

    def close(self):
        self.closed = True


@pytest.fixture
def fake_openslide(monkeypatch):
    fake_module = types.SimpleNamespace(
        OpenSlide=_FakeOpenSlide,
        lowlevel=types.SimpleNamespace(OpenSlideError=_FakeLowlevelError),
    )
    monkeypatch.setattr(openslide_reader, "_import_openslide", lambda: fake_module)
    return fake_module


def test_openslide_reader_safe_dimensions(fake_openslide):
    reader = openslide_reader.OpenSlideReader("dummy.svs")
    g = reader.geometry
    # raw 15387 is trimmed to the 256-px tile grid: 60 * 256 = 15360
    assert g.level0_size == (15360, 14848)
    # level 0 dims are the *safe* size (regression: full-level reads must not cross the bad tile)
    assert g.level_dimensions[0] == (15360, 14848)
    assert g.mpp == pytest.approx(0.25)
    assert g.objective_power == 40.0


def test_openslide_reader_thumbnail_avoids_bad_edge(fake_openslide):
    reader = openslide_reader.OpenSlideReader("dummy.svs")
    # thumbnail reads a full level; with safe dims it must not hit the malformed tile
    thumb = reader.thumbnail(max_size=256)
    assert max(thumb.size) <= 256
    assert thumb.image.shape[2] == 3  # RGBA -> RGB


def test_openslide_reader_read_region_rgb(fake_openslide):
    reader = openslide_reader.OpenSlideReader("dummy.svs")
    region = reader.read_region((0, 0), 0, (128, 128))
    assert region.shape == (128, 128, 3)
    assert region.dtype == np.uint8


def test_openslide_reader_wraps_backend_error(fake_openslide):
    from smear2cell.exceptions import SlideReadError

    reader = openslide_reader.OpenSlideReader("dummy.svs")
    with pytest.raises(SlideReadError):
        reader.read_region((15300, 0), 0, (256, 256))  # crosses the malformed edge tile


def test_thumbnail_chunked_matches_single_read():
    """Large levels are thumbnailed chunk by chunk without loading the whole level."""
    from smear2cell import ArraySlideReader

    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (8, 10, 3), dtype=np.uint8)
    img = np.kron(base, np.ones((200, 200, 1), dtype=np.uint8))[:1500]  # 1500 x 2000
    reader = ArraySlideReader(img)
    whole = reader.thumbnail(200, chunk=4096).image           # single-read path
    chunked = reader.thumbnail(200, chunk=256, num_workers=3).image
    assert chunked.shape == whole.shape == (150, 200, 3)
    diff = np.abs(chunked.astype(int) - whole.astype(int))
    assert np.median(diff) == 0 and diff.mean() < 5  # resampling differs only at colour edges
