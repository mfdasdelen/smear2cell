"""DinoBloom cell encoder (DINOv2 ViT backbone).

A second built-in encoder and a worked example of adding one. DinoBloom weights are
public on HuggingFace (``MarrLab/DinoBloom``), so this runs out of the box (given
network access) — unlike SuperBloom, which is local for now.
"""

from __future__ import annotations

import torch

from . import register_cell_encoder
from .base import BaseCellEncoder

_VARIANTS = {
    "s": ("dinov2_vits14", 384),
    "b": ("dinov2_vitb14", 768),
    "l": ("dinov2_vitl14", 1024),
    "g": ("dinov2_vitg14", 1536),
}


@register_cell_encoder("dinobloom", "dinobloom-s", "dinobloom-b", "dinobloom-l", "dinobloom-g")
class DinoBloomEncoder(BaseCellEncoder):
    """DINOv2 ViT DinoBloom. ``dinobloom`` == ``dinobloom-b`` (ViT-B, 768-d)."""

    def _build(
        self,
        variant: str | None = None,
        weights_path: str | None = None,
        model_name: str | None = None,
        **kwargs,
    ):
        import torch.nn as nn
        from huggingface_hub import hf_hub_download
        from torchvision import transforms

        if variant is None:
            suffix = (model_name or "").rsplit("-", 1)[-1]
            variant = suffix if suffix in _VARIANTS else "b"
        backbone_name, embed_dim = _VARIANTS[variant]
        self.enc_name = f"dinobloom-{variant}"
        self.embed_dim = embed_dim

        model = torch.hub.load("facebookresearch/dinov2", backbone_name)
        ckpt_path = weights_path or hf_hub_download(
            repo_id="MarrLab/DinoBloom", filename=f"pytorch_model_{variant}.bin"
        )
        ckpt = torch.load(ckpt_path, map_location="cpu")
        num_tokens = int(1 + (224 / 14) ** 2)
        model.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, embed_dim))
        model.load_state_dict(ckpt, strict=True)

        transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )
        return model, transform, torch.float32
