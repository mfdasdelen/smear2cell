"""Resolve the default YOLO cell model for the batch pipeline.

Two models are published:

* ``det`` (default) — the single-class cell **detector** (boxes);
* ``seg`` — the single-class cell **segmentation** model (boxes + whole-cell masks).

Precedence (first hit wins):
  1. an explicit ``--weights /path/to/model.pt`` (or any truthy value passed in);
  2. the ``SMEAR2CELL_WEIGHTS`` env var (det) / ``SMEAR2CELL_SEG_WEIGHTS`` (seg), a local path;
  3. the checkpoint on HuggingFace, downloaded + cached on first use.

The HF repo/files can be overridden with ``SMEAR2CELL_WEIGHTS_REPO`` and
``SMEAR2CELL_WEIGHTS_FILE`` / ``SMEAR2CELL_SEG_WEIGHTS_FILE`` without touching the code.
"""

from __future__ import annotations

import os

# Default published checkpoints. Override via env if you host them elsewhere.
DEFAULT_REPO = os.environ.get("SMEAR2CELL_WEIGHTS_REPO", "MarrLab/smear2cell-cell-yolo")
DEFAULT_FILES = {
    "det": os.environ.get("SMEAR2CELL_WEIGHTS_FILE", "best.pt"),
    "seg": os.environ.get("SMEAR2CELL_SEG_WEIGHTS_FILE", "best_seg.pt"),
}
DEFAULT_FILE = DEFAULT_FILES["det"]  # backwards compatible name
_ENV_PATH = {"det": "SMEAR2CELL_WEIGHTS", "seg": "SMEAR2CELL_SEG_WEIGHTS"}


def resolve_weights(weights: str | None, model: str = "det") -> str:
    """Return a local path to the YOLO weights, downloading the default if needed."""
    if model not in DEFAULT_FILES:
        raise SystemExit(f"unknown model {model!r}; choose from {sorted(DEFAULT_FILES)}")
    if weights:
        return str(weights)
    env = os.environ.get(_ENV_PATH[model])
    if env:
        return env
    filename = DEFAULT_FILES[model]
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "The default cell model is downloaded from HuggingFace, which needs "
            "huggingface_hub. Install the pipeline extra:\n"
            "    pip install 'smear2cell[pipeline]'\n"
            "or pass your own checkpoint with --weights /path/to/model.pt"
        ) from exc
    try:
        return hf_hub_download(repo_id=DEFAULT_REPO, filename=filename)
    except Exception as exc:  # pragma: no cover
        raise SystemExit(
            f"Could not download the default {model} weights ({DEFAULT_REPO}/{filename}): {exc}\n"
            f"Pass --weights /path/to/model.pt, or set {_ENV_PATH[model]} / "
            "SMEAR2CELL_WEIGHTS_REPO + SMEAR2CELL_WEIGHTS_FILE / SMEAR2CELL_SEG_WEIGHTS_FILE."
        ) from exc
