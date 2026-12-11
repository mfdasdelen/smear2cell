import numpy as np

from smear2cell import ArraySlideReader
from smear2cell.config import ExecutionConfig, TilingConfig
from smear2cell.geometry import SlideGeometry
from smear2cell.tiling import build_tile_grid, iter_tile_batches, read_tiles


def test_build_grid_level0_no_overlap():
    g = SlideGeometry(level0_size=(1024, 512))
    tiles = build_tile_grid(g, TilingConfig(tile_size=256, overlap=0))
    assert len(tiles) == (1024 // 256) * (512 // 256)
    assert tiles[0].x0 == 0 and tiles[0].y0 == 0
    assert all(t.width == 256 and t.downsample == 1.0 for t in tiles)
    # indices are unique and contiguous
    assert [t.index for t in tiles] == list(range(len(tiles)))


def test_build_grid_with_overlap_covers_edges():
    g = SlideGeometry(level0_size=(1000, 700))
    tiles = build_tile_grid(g, TilingConfig(tile_size=256, overlap=64))
    # every tile footprint stays inside the slide
    for t in tiles:
        fw, fh = t.footprint
        assert t.x0 + fw <= 1000
        assert t.y0 + fh <= 700


def test_build_grid_magnification_uses_downsample():
    g = SlideGeometry(
        level0_size=(4000, 4000),
        level_downsamples=(1.0, 2.0, 4.0),
        objective_power=40.0,
    )
    tiles = build_tile_grid(g, TilingConfig(tile_size=256, magnification=10))
    assert tiles[0].level == 2
    assert tiles[0].downsample == 4.0
    assert tiles[0].footprint == (1024, 1024)  # 256 * 4


def test_iter_tile_batches_reads_all():
    img = np.zeros((512, 512, 3), np.uint8)
    reader = ArraySlideReader(img)
    tiles = build_tile_grid(reader.geometry, TilingConfig(tile_size=128))
    seen = 0
    for batch_tiles, batch_imgs in iter_tile_batches(
        reader, tiles, ExecutionConfig(batch_size=3, num_workers=2)
    ):
        assert len(batch_tiles) == len(batch_imgs)
        for img_arr in batch_imgs:
            assert img_arr.shape == (128, 128, 3)
        seen += len(batch_tiles)
    assert seen == len(tiles)


def test_read_tiles_order_preserved():
    img = np.random.default_rng(0).integers(0, 255, (256, 256, 3), dtype=np.uint8)
    reader = ArraySlideReader(img)
    tiles = build_tile_grid(reader.geometry, TilingConfig(tile_size=64))
    got_tiles, got_imgs = read_tiles(reader, tiles, ExecutionConfig(batch_size=4, num_workers=3))
    assert [t.index for t in got_tiles] == [t.index for t in tiles]
    # spot-check that a tile's pixels match a direct read
    assert np.array_equal(got_imgs[0], reader.read_tile(tiles[0]))


def test_iter_tile_batches_empty():
    reader = ArraySlideReader(np.zeros((10, 10, 3), np.uint8))
    assert list(iter_tile_batches(reader, [], ExecutionConfig())) == []
