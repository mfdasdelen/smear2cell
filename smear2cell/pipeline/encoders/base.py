"""Base class for cell-crop feature encoders.

A cell encoder wraps a pretrained backbone that turns a single-cell crop into an
embedding vector. Subclasses implement :meth:`_build`, returning the backbone
module, the eval image transform (PIL -> tensor), and the autocast precision.

This mirrors the ``BasePatchEncoder`` pattern used in TRIDENT and the MarrLab
``hematoVbenchmark`` patch-encoder zoo, so an encoder written for either drops in
here with minimal changes.
"""

from __future__ import annotations

import torch


class BaseCellEncoder(torch.nn.Module):
    """A pretrained backbone + its eval transform, producing one vector per crop.

    Subclasses set :attr:`enc_name` / :attr:`embed_dim` and implement :meth:`_build`
    to return ``(model, eval_transforms, precision)``. ``forward`` returns the
    embedding for a batch of transformed crops; override it for backbones that need
    a custom forward (e.g. taking a CLS token out of a dict).
    """

    #: short identifier written into the feature file (e.g. "superbloom-l").
    enc_name: str | None = None
    #: output embedding dimensionality, when known ahead of a forward pass.
    embed_dim: int | None = None

    def __init__(self, **build_kwargs):
        super().__init__()
        self.model, self.eval_transforms, self.precision = self._build(**build_kwargs)

    def _build(self, **build_kwargs):
        """Return ``(model, eval_transforms, precision)``. Implemented by subclasses."""
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
