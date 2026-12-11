"""Deep-learning tile quality control.

:class:`ModelQC` runs a trained image classifier on each tile and keeps tiles whose
probability for a chosen class clears a threshold. It is framework-light by design:
Torch is imported lazily, the architecture is pluggable via ``model_builder``, and
an already-loaded model can be injected directly — so the core package never depends
on Torch and users can bring any classifier.

The default builder reproduces the reference DenseNet-121 binary QC head, so
``ModelQC("qc_densenet121.pt")`` loads the SuperBloom QC checkpoint out of the box.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from ..exceptions import ConfigurationError, MissingDependencyError
from .base import QCResult, QualityCheck


def _import_torch():
    try:
        import torch

        return torch
    except ImportError as exc:  # pragma: no cover
        raise MissingDependencyError("torch", "ModelQC", extra="torch") from exc


def build_densenet121_binary(num_classes: int = 2):
    """Default architecture: ImageNet-less DenseNet-121 with an ``num_classes`` head."""
    _import_torch()
    try:
        import torch.nn as nn
        from torchvision.models import densenet121
    except ImportError as exc:  # pragma: no cover
        raise MissingDependencyError("torchvision", "ModelQC", extra="torch") from exc
    model = densenet121(weights=None)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model


def _default_transform():
    """ImageNet eval transform (ToTensor + Normalize) as a numpy->tensor callable."""
    import torch
    from torchvision import transforms

    norm = transforms.Normalize(
        mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
    )

    def transform(image: np.ndarray):
        t = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float() / 255.0
        return norm(t)

    return transform


class ModelQC(QualityCheck):
    """Tile QC by a trained Torch classifier.

    Parameters
    ----------
    model_path:
        Path to a checkpoint. Loaded into a model from ``model_builder`` (a plain
        ``state_dict`` or a ``{"model": state_dict}`` wrapper are both accepted).
    model:
        An already-instantiated ``torch.nn.Module`` (mutually exclusive with
        ``model_path``); use this to inject any architecture.
    transform:
        ``numpy RGB -> torch.Tensor(C,H,W)`` preprocessing. Defaults to ImageNet
        normalisation.
    threshold:
        Minimum probability of ``positive_index`` for a tile to pass.
    device:
        Torch device string (e.g. ``"cuda:0"``, ``"cpu"``).
    """

    name = "model_qc"

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        model=None,
        transform: Callable | None = None,
        threshold: float = 0.5,
        positive_index: int = 1,
        device: str = "cpu",
        model_builder: Callable[[], object] | None = None,
        name: str | None = None,
    ) -> None:
        torch = _import_torch()
        if (model_path is None) == (model is None):
            raise ConfigurationError("Provide exactly one of model_path or model.")
        self.threshold = float(threshold)
        self.positive_index = int(positive_index)
        self.device = torch.device(device)
        if name:
            self.name = name

        if model is None:
            builder = model_builder or build_densenet121_binary
            model = builder()
            ckpt = torch.load(str(model_path), map_location="cpu", weights_only=False)
            state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
            model.load_state_dict(state)
        self.model = model.eval().to(self.device)
        self.transform = transform or _default_transform()
        self._model_path = str(model_path) if model_path else None

    def evaluate(self, image: np.ndarray) -> QCResult:
        return self.evaluate_batch([image])[0]

    def evaluate_batch(self, images: list[np.ndarray]) -> list[QCResult]:
        torch = _import_torch()
        if not images:
            return []
        batch = torch.stack([self.transform(im) for im in images]).to(self.device)
        with torch.no_grad():
            use_amp = self.device.type == "cuda"
            with torch.autocast(self.device.type, enabled=use_amp):
                logits = self.model(batch)
            probs = torch.softmax(logits.float(), dim=1)[:, self.positive_index]
        probs = probs.cpu().numpy()
        results = []
        for p in probs:
            p = float(p)
            passed = p >= self.threshold
            results.append(
                QCResult(
                    passed=passed,
                    score=p,
                    reason=None if passed else "model QC below threshold",
                    method=self.name,
                    metrics={"probability": p},
                )
            )
        return results

    def describe(self) -> dict:
        return {
            **super().describe(),
            "threshold": self.threshold,
            "positive_index": self.positive_index,
            "model_path": self._model_path,
        }
