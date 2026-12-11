"""Device auto-detection and reporting."""

import logging

import pytest

from smear2cell import device as devmod
from smear2cell import resolve_device


@pytest.fixture
def no_gpu(monkeypatch):
    monkeypatch.setattr(devmod, "cuda_available", lambda: False)


@pytest.fixture
def has_gpu(monkeypatch):
    monkeypatch.setattr(devmod, "cuda_available", lambda: True)


def test_auto_resolves_to_cpu_without_gpu(no_gpu):
    assert resolve_device("auto") == "cpu"


def test_auto_resolves_to_cuda_with_gpu(has_gpu):
    assert resolve_device("auto") == "cuda:0"


def test_explicit_values_passthrough(no_gpu):
    assert resolve_device("cuda:0") == "cuda:0"
    assert resolve_device("0") == "0"
    assert resolve_device("cpu") == "cpu"


def test_warns_when_cpu_but_gpu_available(has_gpu, caplog):
    with caplog.at_level(logging.WARNING, logger="smear2cell.device"):
        assert resolve_device("cpu") == "cpu"
    assert any("GPU is available" in r.message for r in caplog.records)


def test_no_warning_cpu_without_gpu(no_gpu, caplog):
    with caplog.at_level(logging.WARNING, logger="smear2cell.device"):
        resolve_device("cpu")
    assert not any(r.levelno >= logging.WARNING for r in caplog.records)


def test_empty_or_none_defaults_to_auto(no_gpu):
    assert resolve_device("") == "cpu"
    assert resolve_device(None) == "cpu"
