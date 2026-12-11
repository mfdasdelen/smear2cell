import numpy as np
import pytest

from smear2cell.exceptions import ConfigurationError
from smear2cell.geometry import (
    SlideGeometry,
    Tile,
    centers_from_bboxes,
    tile_origins,
)


def test_tile_origins_basic():
    assert tile_origins(1000, 256, 256) == [0, 256, 512, 744]  # last shifted inward
    assert tile_origins(256, 256, 256) == [0]
    assert tile_origins(200, 256, 256) == [0]  # dim < tile
    assert tile_origins(512, 256, 128) == [0, 128, 256]


def test_tile_origins_last_window_in_bounds():
    for dim in (513, 700, 1023, 4097):
        origins = tile_origins(dim, 256, 200)
        assert all(o + 256 <= dim for o in origins)
        assert origins[-1] == dim - 256


def test_tile_origins_invalid():
    with pytest.raises(ConfigurationError):
        tile_origins(100, 0, 10)


def test_tile_local_to_global_level0():
    tile = Tile(index=0, x0=100, y0=200, width=64, height=64, level=0, downsample=1.0)
    g = tile.local_to_global(np.array([[10, 20], [0, 0]]))
    assert np.allclose(g, [[110, 220], [100, 200]])


def test_tile_local_to_global_downsampled():
    # A tile read at downsample 4: local pixel (5, 5) is 20 level-0 px from the origin.
    tile = Tile(index=0, x0=1000, y0=2000, width=64, height=64, level=2, downsample=4.0)
    g = tile.local_to_global(np.array([[5, 5]]))
    assert np.allclose(g, [[1020, 2020]])
    assert tile.footprint == (256, 256)


def test_tile_bbox_to_global():
    tile = Tile(index=0, x0=50, y0=60, width=32, height=32, downsample=2.0)
    gb = tile.local_bbox_to_global(np.array([1, 2, 3, 4]))
    assert np.allclose(gb, [52, 64, 56, 68])


def test_slide_geometry_defaults_and_mpp():
    g = SlideGeometry(level0_size=(1000, 800), level_downsamples=(1.0, 4.0), mpp_x=0.25, mpp_y=0.25)
    assert g.width == 1000 and g.height == 800
    assert g.level_count == 2
    assert g.level_dimensions[1] == (250, 200)
    assert g.mpp == pytest.approx(0.25)
    assert g.microns_to_pixels(10) == 40


def test_resolve_level_explicit_and_magnification():
    g = SlideGeometry(
        level0_size=(4000, 4000),
        level_downsamples=(1.0, 2.0, 4.0, 8.0),
        objective_power=40.0,
    )
    assert g.resolve_level(level=2) == (2, 4.0)
    # 10x on a 40x slide -> downsample 4 -> level 2
    level, ds = g.resolve_level(magnification=10)
    assert level == 2 and ds == 4.0
    # default: level 0
    assert g.resolve_level() == (0, 1.0)


def test_resolve_level_errors():
    g = SlideGeometry(level0_size=(100, 100), level_downsamples=(1.0,))
    with pytest.raises(ConfigurationError):
        g.resolve_level(level=0, magnification=10)
    with pytest.raises(ConfigurationError):
        g.resolve_level(level=5)
    with pytest.raises(ConfigurationError):
        g.resolve_level(magnification=10)  # no objective power


def test_microns_without_mpp_raises():
    g = SlideGeometry(level0_size=(100, 100))
    with pytest.raises(ConfigurationError):
        g.microns_to_pixels(10)


def test_centers_from_bboxes():
    boxes = np.array([[0, 0, 10, 20], [5, 5, 15, 25]])
    c = centers_from_bboxes(boxes)
    assert np.allclose(c, [[5, 10], [10, 15]])
