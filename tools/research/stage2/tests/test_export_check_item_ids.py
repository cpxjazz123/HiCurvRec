"""The export check must tolerate host-index ``item_ids`` surfaces (Issue #842)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.research.stage2.export_check import infer_tokens  # noqa: E402


class _HostIndexTensor:
    """A CUDA-looking item-id tensor whose ``cpu()`` returns real host indices."""

    def __init__(self, values):
        self._host = torch.as_tensor(values, dtype=torch.int64)
        self.device = type("Device", (), {"type": "cuda"})()

    def cpu(self):
        return self._host


class HostOnlyModel:
    def get_indices(self, vectors, item_ids=None, **kwargs):
        if item_ids is not None and getattr(item_ids, "device", None) is not None:
            if item_ids.device.type != "cpu":
                raise TypeError("can't convert cuda:0 device type tensor to numpy")
        return torch.zeros(len(vectors), 3, dtype=torch.int64)


def test_cuda_item_ids_fall_back_to_host_indices():
    model = HostOnlyModel()
    vectors = torch.zeros(5, 4)
    tokens = infer_tokens(model, vectors, {"item_ids": _HostIndexTensor(np.arange(5))}, "cpu")
    assert tokens.shape == (5, 3)
    assert tokens.dtype == np.int64


def test_type_errors_without_item_ids_are_not_swallowed():
    class Broken:
        def get_indices(self, vectors, **kwargs):
            raise TypeError("real inference failure")

    try:
        infer_tokens(Broken(), torch.zeros(2, 4), {}, "cpu")
    except TypeError as exc:
        assert "real inference failure" in str(exc)
    else:
        raise AssertionError("a TypeError without item_ids must propagate")
