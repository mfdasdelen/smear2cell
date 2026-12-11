"""Batch smear-processing pipeline built on the pure ``smear2cell`` core.

Install with the ``pipeline`` extra (pulls the full runtime + huggingface_hub)::

    pip install "smear2cell[pipeline]"

Then process a directory of whole-slide images end to end with the bundled
default configuration and the default HuggingFace YOLO cell detector::

    smear2cell-process --input ./smears --out-dir ./out

or from Python::

    from smear2cell.pipeline.run import main
    main(["--input", "./smears", "--out-dir", "./out"])
"""

from .run import main

__all__ = ["main"]
