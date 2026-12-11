"""SuperBloom cell encoder (DINOv3 ViT backbone) — the default feature extractor.

SuperBloom is a hematology-domain self-supervised DINOv3 model. The checkpoint is
**local** today; set ``SMEAR2CELL_SUPERBLOOM_WEIGHTS`` to its ``.pth`` path. When the
weights are published to HuggingFace, the defaults below download + cache it instead,
with no code change.

Two external pieces are needed at build time:
  * the ``dinov3`` package (the backbone builders). It is not on PyPI; ``pip install
    "dinov3 @ git+https://github.com/facebookresearch/dinov3.git"`` or point
    ``SMEAR2CELL_DINOV3_PATH`` at a local clone (added to ``sys.path``).
  * the SuperBloom checkpoint (``superbloom-l.pth`` / ``superbloom-s.pth``).
"""

from __future__ import annotations

import os
import sys

import torch

from . import register_cell_encoder
from .base import BaseCellEncoder

# Published checkpoint (used when no local path is given). Override via env.
DEFAULT_REPO = os.environ.get("SMEAR2CELL_SUPERBLOOM_REPO", "MarrLab/SuperBloom")

_VARIANTS = {
    "s": ("dinov3_vits16", 384),
    "l": ("dinov3_vitl16", 1024),
}


def _resolve_dinov3():
    """Import the dinov3 backbone builders, honouring SMEAR2CELL_DINOV3_PATH."""
    local = os.environ.get("SMEAR2CELL_DINOV3_PATH")
    if local and local not in sys.path:
        sys.path.insert(0, local)
    try:
        from dinov3.hub.backbones import dinov3_vitl16, dinov3_vits16
    except ImportError as exc:  # pragma: no cover - environment-dependent
        raise SystemExit(
            "SuperBloom needs the 'dinov3' package. Install it "
            '(pip install "dinov3 @ git+https://github.com/facebookresearch/dinov3.git") '
            "or set SMEAR2CELL_DINOV3_PATH to a local clone."
        ) from exc
    return {"s": dinov3_vits16, "l": dinov3_vitl16}


def _resolve_weights(weights_path: str | None, variant: str) -> str:
    """Local path if given/env-set, else download the default checkpoint from HF."""
    if weights_path:
        return str(weights_path)
    env = os.environ.get("SMEAR2CELL_SUPERBLOOM_WEIGHTS")
    if env:
        return env
    filename = os.environ.get("SMEAR2CELL_SUPERBLOOM_FILE", f"superbloom-{variant}.pth")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "SuperBloom weights come from HuggingFace by default, which needs "
            "huggingface_hub (pip install 'smear2cell[pipeline]'), or set "
            "SMEAR2CELL_SUPERBLOOM_WEIGHTS to a local .pth path."
        ) from exc
    try:
        return hf_hub_download(repo_id=DEFAULT_REPO, filename=filename)
    except Exception as exc:  # pragma: no cover
        raise SystemExit(
            f"Could not fetch SuperBloom weights ({DEFAULT_REPO}/{filename}): {exc}\n"
            "SuperBloom may not be on HuggingFace yet — set SMEAR2CELL_SUPERBLOOM_WEIGHTS "
            "to the local checkpoint, or SMEAR2CELL_SUPERBLOOM_REPO/_FILE to its location."
        ) from exc


@register_cell_encoder("superbloom", "superbloom-l", "superbloom-s")
class SuperBloomEncoder(BaseCellEncoder):
    """DINOv3 ViT SuperBloom. ``superbloom`` == ``superbloom-l`` (ViT-L, 1024-d)."""

    def _build(
        self,
        variant: str | None = None,
        weights_path: str | None = None,
        model_name: str | None = None,
        **kwargs,
    ):
        # `superbloom`/`superbloom-l` -> ViT-L; `superbloom-s` -> ViT-S.
        if variant is None:
            variant = "s" if (model_name or "").endswith("-s") else "l"
        if variant not in _VARIANTS:
            raise ValueError(f"unknown SuperBloom variant {variant!r}; choose from {list(_VARIANTS)}")
        from torchvision.transforms import InterpolationMode, transforms

        builder_name, embed_dim = _VARIANTS[variant]
        self.enc_name = f"superbloom-{variant}"
        self.embed_dim = embed_dim

        builders = _resolve_dinov3()
        model = builders[variant](pretrained=False)

        ckpt_path = _resolve_weights(weights_path, variant)
        pretrained = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        # SuperBloom checkpoints store the EMA 'teacher'; keep the backbone weights.
        state = pretrained["teacher"] if "teacher" in pretrained else pretrained
        clean = {
            k.replace("backbone.", ""): v
            for k, v in state.items()
            if "dino_head" not in k and "ibot_head" not in k
        }
        model.load_state_dict(clean, strict=True)

        transform = transforms.Compose(
            [
                transforms.Resize(224, interpolation=InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )
        return model, transform, torch.float16
