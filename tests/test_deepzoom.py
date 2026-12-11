"""DeepZoomReader tests against a tiny synthetic DZI tile pyramid on disk."""

import numpy as np
from PIL import Image

from smear2cell import open_slide
from smear2cell.io.deepzoom_reader import DeepZoomReader

WIDTH, HEIGHT, TILE = 1200, 800, 512
# max DZI level = ceil(log2(max(W,H))); that level is full resolution.
MAX_LEVEL = 11  # ceil(log2(1200))


def _write_dzi(root, name="slide"):
    """Create <name>.dzi + <name>_files/<max_level>/<col>_<row>.png (Overlap=0)."""
    dzi = root / f"{name}.dzi"
    dzi.write_text(
        f'<?xml version="1.0"?>\n'
        f'<Image TileSize="{TILE}" Overlap="0" Format="png" '
        f'xmlns="http://schemas.microsoft.com/deepzoom/2008">'
        f'<Size Width="{WIDTH}" Height="{HEIGHT}"/></Image>'
    )
    level_dir = root / f"{name}_files" / str(MAX_LEVEL)
    level_dir.mkdir(parents=True)
    n_cols = (WIDTH + TILE - 1) // TILE
    n_rows = (HEIGHT + TILE - 1) // TILE
    for col in range(n_cols):
        for row in range(n_rows):
            cw = min(TILE, WIDTH - col * TILE)
            ch = min(TILE, HEIGHT - row * TILE)
            # each tile a solid colour encoding its (col, row)
            tile = np.empty((ch, cw, 3), np.uint8)
            tile[:] = (col * 40, row * 40, 100)
            Image.fromarray(tile).save(level_dir / f"{col}_{row}.png")
    return dzi


def test_deepzoom_geometry(tmp_path):
    dzi = _write_dzi(tmp_path)
    reader = DeepZoomReader(dzi)
    assert reader.geometry.level0_size == (WIDTH, HEIGHT)
    assert reader.geometry.level_count >= 1


def test_deepzoom_read_region_stitches_tiles(tmp_path):
    reader = DeepZoomReader(_write_dzi(tmp_path))
    full = reader.read_region((0, 0), 0, (WIDTH, HEIGHT))
    assert full.shape == (HEIGHT, WIDTH, 3)
    # pixels come from the correct (col, row) tile
    assert np.array_equal(full[10, 10], [0, 0, 100])       # col 0, row 0
    assert np.array_equal(full[10, 600], [40, 0, 100])     # col 1, row 0
    assert np.array_equal(full[600, 10], [0, 40, 100])     # col 0, row 1
    assert np.array_equal(full[600, 1100], [80, 40, 100])  # col 2, row 1


def test_deepzoom_partial_read(tmp_path):
    reader = DeepZoomReader(_write_dzi(tmp_path))
    region = reader.read_region((550, 0), 0, (100, 100))  # inside col 1, row 0
    assert region.shape == (100, 100, 3)
    assert np.array_equal(region[0, 0], [40, 0, 100])


def test_open_slide_dispatches_to_deepzoom_for_directory(tmp_path):
    slide_dir = tmp_path / "scopio_slide"
    slide_dir.mkdir()
    _write_dzi(slide_dir, name="scan")
    reader = open_slide(slide_dir)
    assert isinstance(reader, DeepZoomReader)
    assert reader.geometry.level0_size == (WIDTH, HEIGHT)
