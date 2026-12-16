"""Issue #1168: v62 adapter discovery and frozen-prefix rejection."""
from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/_archive/TIGER_2018_graphrecip_v62_prefanchor_rq"

sys_path = None


def _load():
    spec = importlib.util.spec_from_file_location(
        "issue1168_export_check", REPO / "tools/stage2_identity/export_check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_v62_adapter_is_discovered_with_ExportRQVAE():
    module = _load()
    adapter = module._load_export_adapter(TREE)
    assert adapter is not None
    assert hasattr(adapter, "ExportRQVAE")


def test_missing_v62_adapter_raises_instead_of_plain_fallback():
    module = _load()
    fake = REPO / "results/research/issue1168/fake_v62_tree"
    try:
        fake.mkdir(parents=True, exist_ok=True)
        (fake / "train_rqvae.py").write_text("import v62_wiring\n", encoding="utf-8")
        with pytest.raises(RuntimeError, match="v62"):
            module._load_export_adapter(fake)
    finally:
        shutil.rmtree(fake, ignore_errors=True)


def test_plain_get_indices_with_shifted_l2_is_rejected_by_v62_gate():
    module = _load()
    adapter = module._load_export_adapter(TREE)
    tokens = adapter._tokens().copy()
    tokens[0, 1] = (tokens[0, 1] + 1) % 256
    with pytest.raises(RuntimeError, match="col2"):
        adapter.assert_frozen_l12(tokens)
