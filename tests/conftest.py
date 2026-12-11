"""Shared fixtures and synthetic-slide helpers for the test suite.

Everything runs on small in-memory :class:`ArraySlideReader` slides, so the tests
need no real WSIs and no OpenSlide/Torch/Ultralytics.
"""

from __future__ import annotations

import numpy as np
import pytest

from smear2cell import ArraySlideReader


def make_blob_image(
    size: tuple[int, int] = (1200, 1600),
    centers: list[tuple[int, int]] | None = None,
    radius: int = 16,
    bg: int = 245,
    blob_rgb: tuple[int, int, int] = (110, 40, 140),
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """White-ish image with purple circular 'nuclei' at ``centers`` (H, W order for size)."""
    h, w = size
    img = np.full((h, w, 3), bg, np.uint8)
    if centers is None:
        rng = np.random.default_rng(0)
        centers = [
            (int(rng.integers(80, w - 80)), int(rng.integers(80, h - 80))) for _ in range(40)
        ]
    yy, xx = np.ogrid[:h, :w]
    for cx, cy in centers:
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius * radius
        img[mask] = blob_rgb
    return img, centers


@pytest.fixture
def blob_reader():
    """A synthetic slide with 40 pseudo-random nuclei and mpp/objective metadata."""
    img, centers = make_blob_image()
    reader = ArraySlideReader(img, mpp=0.25, objective_power=40.0, slide_id="blobs")
    reader._centers = centers  # type: ignore[attr-defined]
    return reader


@pytest.fixture
def tiny_reader():
    """A very small blank slide, for edge-case tests."""
    img = np.full((300, 400, 3), 200, np.uint8)
    return ArraySlideReader(img, slide_id="tiny")
