"""Cell-crop feature encoders — a small, extensible model registry.

Mirrors the ``encoder_factory`` / name-registry pattern of TRIDENT and the MarrLab
``hematoVbenchmark`` patch-encoder zoo. Built-ins: SuperBloom (default) and DinoBloom.

Add your own encoder three ways:

1. Decorator (in your own code, imported before use)::

       from smear2cell.pipeline.encoders import register_cell_encoder, BaseCellEncoder

       @register_cell_encoder("my-encoder")
       class MyEncoder(BaseCellEncoder):
           def _build(self, weights_path=None, **kwargs):
               model = ...                      # a torch.nn.Module
               transform = ...                  # PIL -> tensor
               self.enc_name, self.embed_dim = "my-encoder", 512
               return model, transform, torch.float32

2. Imperatively: ``register_cell_encoder("my-encoder")(MyEncoder)``.

3. As an installed plugin: expose an entry point in the ``smear2cell.cell_encoders``
   group pointing at a ``BaseCellEncoder`` subclass; it is discovered automatically.

Then select it with ``--cell-encoder my-encoder`` (or ``cell_encoder_factory("my-encoder")``).
"""

from __future__ import annotations

from .base import BaseCellEncoder

__all__ = [
    "BaseCellEncoder",
    "CELL_ENCODER_REGISTRY",
    "register_cell_encoder",
    "cell_encoder_factory",
    "list_cell_encoders",
]

#: name -> BaseCellEncoder subclass.
CELL_ENCODER_REGISTRY: dict[str, type[BaseCellEncoder]] = {}
_ENTRYPOINTS_LOADED = False


def register_cell_encoder(*names: str):
    """Class decorator registering an encoder under one or more names."""

    def _register(cls: type[BaseCellEncoder]) -> type[BaseCellEncoder]:
        for name in names:
            CELL_ENCODER_REGISTRY[name] = cls
        return cls

    return _register


def _load_entrypoints() -> None:
    """Discover third-party encoders exposed via the 'smear2cell.cell_encoders' group."""
    global _ENTRYPOINTS_LOADED
    if _ENTRYPOINTS_LOADED:
        return
    _ENTRYPOINTS_LOADED = True
    try:
        from importlib.metadata import entry_points

        eps = entry_points(group="smear2cell.cell_encoders")
    except Exception:  # pragma: no cover - old Python / metadata quirks
        return
    for ep in eps:
        try:
            obj = ep.load()
        except Exception:  # pragma: no cover - a broken plugin must not break others
            continue
        if isinstance(obj, type) and issubclass(obj, BaseCellEncoder):
            CELL_ENCODER_REGISTRY.setdefault(ep.name, obj)


def list_cell_encoders() -> list[str]:
    """All registered encoder names (built-ins + any discovered plugins)."""
    _load_entrypoints()
    return sorted(CELL_ENCODER_REGISTRY)


def cell_encoder_factory(model_name: str, **kwargs) -> BaseCellEncoder:
    """Instantiate a registered cell encoder by name.

    ``model_name`` is forwarded to the encoder (as ``model_name=``) so variant-aware
    encoders can pick the right size (e.g. ``superbloom-s`` -> ViT-S). Extra kwargs
    (e.g. ``weights_path``) are passed through to the encoder's ``_build``.
    """
    _load_entrypoints()
    if model_name not in CELL_ENCODER_REGISTRY:
        raise ValueError(
            f"Unknown cell encoder {model_name!r}. Available: {list_cell_encoders()}"
        )
    kwargs.setdefault("model_name", model_name)
    return CELL_ENCODER_REGISTRY[model_name](**kwargs)


# Register the built-in encoders (import for side effects).
from . import dinobloom, superbloom  # noqa: E402,F401
