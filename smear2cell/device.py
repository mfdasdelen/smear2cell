"""Compute-device resolution and reporting.

``resolve_device`` turns a requested device string (including ``"auto"``) into a
concrete device, logs which one the pipeline will run on, and — importantly — warns
loudly when it is about to run on CPU while a CUDA GPU is actually available (the
classic "forgot ``--device``, GPU sat idle" footgun that makes detection ~10-20x
slower). Torch is imported lazily, so this works even in a Torch-free install.
"""

from __future__ import annotations

from .logging_utils import get_logger

_log = get_logger("device")


def cuda_available() -> bool:
    """True if a CUDA GPU is usable (False if Torch isn't installed)."""
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001 - torch missing or broken -> treat as no GPU
        return False


def _describe_cuda(device: str) -> str:
    try:
        import torch

        idx = 0
        if ":" in device:
            idx = int(device.split(":", 1)[1])
        elif device.isdigit():
            idx = int(device)
        name = torch.cuda.get_device_name(idx)
        return f"{device} ({name})"
    except Exception:  # noqa: BLE001
        return device


def resolve_device(device: str = "auto") -> str:
    """Resolve ``device`` (``"auto"``/``"cuda:0"``/``"0"``/``"cpu"``) and report it.

    ``"auto"`` picks ``"cuda:0"`` when a GPU is available, else ``"cpu"``. Any other
    value is honoured as-is. Logs the chosen device at INFO, and a WARNING if it will
    run on CPU despite a visible GPU.
    """
    has_gpu = cuda_available()
    requested = (device or "auto").strip()

    if requested == "auto":
        resolved = "cuda:0" if has_gpu else "cpu"
    else:
        resolved = requested

    is_cpu = resolved.lower() == "cpu"
    if is_cpu:
        if has_gpu:
            _log.warning(
                "pipeline device = CPU, but a CUDA GPU is available. Detection will be "
                "~10-20x slower. Pass device='cuda:0' (or 'auto') to use the GPU."
            )
        else:
            _log.info("pipeline device = CPU (no CUDA GPU detected)")
    else:
        _log.info("pipeline device = GPU %s", _describe_cuda(resolved))
    return resolved
