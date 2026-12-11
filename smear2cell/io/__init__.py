"""Slide input/output: backend-agnostic readers and the ``open_slide`` factory."""

from __future__ import annotations

from .array_reader import ArraySlideReader
from .base import SlideReader, Thumbnail
from .czi_reader import CziSlideReader
from .deepzoom_reader import DeepZoomReader
from .factory import open_slide, register_reader, slide_name
from .image_reader import ImageSlideReader

__all__ = [
    "SlideReader",
    "Thumbnail",
    "ArraySlideReader",
    "DeepZoomReader",
    "ImageSlideReader",
    "CziSlideReader",
    "open_slide",
    "slide_name",
    "register_reader",
]
