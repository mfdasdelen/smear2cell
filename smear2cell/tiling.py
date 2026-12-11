"""Tile grid construction and efficient, prefetched tile streaming.

Two responsibilities live here:

* :func:`build_tile_grid` turns a :class:`SlideGeometry` + :class:`TilingConfig`
  into an ordered list of :class:`Tile` objects (pure geometry, no I/O).
* :func:`iter_tile_batches` streams the pixels for a list of tiles from a
  :class:`SlideReader` in batches, reading with a thread pool and prefetching a few
  batches ahead so the GPU / QC never waits on disk. Each tile's pixels are read
  **once** here; both the QC and detection stages consume this single stream.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .config import ExecutionConfig, TilingConfig
from .exceptions import SlideReadError
from .geometry import SlideGeometry, Tile, tile_origins
from .io.base import SlideReader
from .logging_utils import get_logger

_log = get_logger("tiling")


def build_tile_grid(geometry: SlideGeometry, config: TilingConfig) -> list[Tile]:
    """Return the ordered list of tiles covering the slide.

    Tile origins are in level-0 coordinates; ``tile_size``/``overlap`` from the
    config are in read-level pixels, so the grid step on the full slide is
    ``stride * downsample`` level-0 pixels.
    """
    level, downsample = geometry.resolve_level(config.level, config.magnification)
    footprint = int(round(config.tile_size * downsample))
    stride0 = max(1, int(round(config.stride * downsample)))

    xs = tile_origins(geometry.width, footprint, stride0)
    ys = tile_origins(geometry.height, footprint, stride0)

    tiles: list[Tile] = []
    idx = 0
    for y0 in ys:
        for x0 in xs:
            tiles.append(
                Tile(
                    index=idx,
                    x0=int(x0),
                    y0=int(y0),
                    width=config.tile_size,
                    height=config.tile_size,
                    level=level,
                    downsample=float(downsample),
                )
            )
            idx += 1
    _log.debug(
        "grid %dx%d = %d tiles at level %d (downsample %.3g)",
        len(xs),
        len(ys),
        len(tiles),
        level,
        downsample,
    )
    return tiles


def qc_view(tile: Tile, qc_level: int, qc_downsample: float) -> Tile:
    """A coarser read of ``tile``'s footprint for quality control.

    Returns a tile with the **same footprint** (same ``x0``/``y0`` and level-0 extent)
    but read at ``qc_level`` — so QC inspects a downsampled version of exactly the
    region detection will later read at full resolution. The ``index`` is preserved so
    the QC verdict can be mapped back to the detection tile.
    """
    fw, fh = tile.footprint
    return Tile(
        index=tile.index,
        x0=tile.x0,
        y0=tile.y0,
        width=max(1, int(round(fw / qc_downsample))),
        height=max(1, int(round(fh / qc_downsample))),
        level=qc_level,
        downsample=float(qc_downsample),
    )


def _chunked(seq: Sequence[Tile], size: int) -> Iterator[list[Tile]]:
    for i in range(0, len(seq), size):
        yield list(seq[i : i + size])


def _read_batch(
    reader: SlideReader, tiles: list[Tile], executor: ThreadPoolExecutor, skip_errors: bool
) -> tuple[list[Tile], list[np.ndarray]]:
    """Read a batch of tiles in parallel, preserving order; drop unreadable ones."""

    def _read(tile: Tile):
        try:
            return reader.read_tile(tile)
        except SlideReadError as exc:
            if not skip_errors:
                raise
            _log.warning("skipping unreadable tile %s: %s", tile.read_location, exc)
            return None

    images = list(executor.map(_read, tiles))
    kept_tiles, kept_imgs = [], []
    for tile, img in zip(tiles, images, strict=True):
        if img is not None:
            kept_tiles.append(tile)
            kept_imgs.append(img)
    return kept_tiles, kept_imgs


def iter_tile_batches(
    reader: SlideReader,
    tiles: Sequence[Tile],
    execution: ExecutionConfig | None = None,
    *,
    skip_errors: bool = True,
) -> Iterator[tuple[list[Tile], list[np.ndarray]]]:
    """Yield ``(tiles, images)`` batches, reading with a thread pool + prefetch.

    Batches are produced in grid order. A background producer keeps up to
    ``execution.prefetch`` batches ready in a queue so consumers never block on I/O.
    Unreadable tiles are skipped (or re-raised if ``skip_errors=False``); a batch may
    therefore be smaller than ``batch_size`` and empty batches are not yielded.
    """
    execution = execution or ExecutionConfig()
    tiles = list(tiles)
    if not tiles:
        return

    batches = list(_chunked(tiles, execution.batch_size))
    result_q: queue.Queue = queue.Queue(maxsize=execution.prefetch)
    sentinel = object()
    error_box: list[BaseException] = []
    stop = threading.Event()  # set when the consumer stops early (e.g. a cell target is met)

    def _put(item) -> bool:
        while not stop.is_set():
            try:
                result_q.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _produce() -> None:
        try:
            with ThreadPoolExecutor(max_workers=execution.num_workers) as executor:
                for batch in batches:
                    if stop.is_set():
                        break
                    kept = _read_batch(reader, batch, executor, skip_errors)
                    if kept[0] and not _put(kept):
                        break
        except BaseException as exc:  # noqa: BLE001 - surfaced on the consumer side
            error_box.append(exc)
        finally:
            _put(sentinel)

    producer = threading.Thread(target=_produce, name="smear2cell-tile-reader", daemon=True)
    producer.start()
    try:
        while True:
            item = result_q.get()
            if item is sentinel:
                break
            yield item
    finally:
        stop.set()
        producer.join()
    if error_box:
        raise error_box[0]


def read_tiles(
    reader: SlideReader, tiles: Iterable[Tile], execution: ExecutionConfig | None = None
) -> tuple[list[Tile], list[np.ndarray]]:
    """Eagerly read all tiles into memory (convenience for small selections/tests)."""
    all_tiles, all_imgs = [], []
    for batch_tiles, batch_imgs in iter_tile_batches(reader, list(tiles), execution):
        all_tiles.extend(batch_tiles)
        all_imgs.extend(batch_imgs)
    return all_tiles, all_imgs
