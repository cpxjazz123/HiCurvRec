"""Issue #1191: shared export adapter contract."""
from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.stage2_identity.export_contract import (  # noqa: E402
    ExportContractError, check_export_module, check_tree,
)


class _GoodAdapter:
    def __init__(self, config=None, model=None, **kwargs):
        if model is not None:
            raise ValueError("plain model rejected")

    def export_sid(self, raw_tokens, *, phase1_sid=None):
        return raw_tokens


def _module(adapter=_GoodAdapter, reject=None, target=None):
    module = types.ModuleType("fake_export")
    module.ExportRQVAE = adapter
    module.build_item_sids = lambda raw, target: raw
    module.reject_plain_get_indices = reject or (lambda model: (_ for _ in ()).throw(ValueError("plain")))
    if target is not None:
        module.build_target = target
    return module


def test_good_export_contract_passes():
    assert check_export_module(_module(), plain_model=object())["passed"] is True


def test_plain_model_bypass_is_rejected():
    def reject(model):
        return model
    with pytest.raises(ExportContractError, match="plain get_indices"):
        check_export_module(_module(reject=reject), plain_model=object())


def test_zero_l4_padding_is_rejected():
    class BadAdapter:
        def __init__(self, config=None, model=None, **kwargs):
            if model is not None:
                raise ValueError("plain model rejected")

        def export_sid(self, raw_tokens, *, phase1_sid=None):
            import numpy as np
            return np.concatenate([raw_tokens, np.zeros((len(raw_tokens), 1))], axis=1)

    with pytest.raises(ExportContractError, match="zero-pad"):
        check_export_module(_module(adapter=BadAdapter))


def test_curvature_override_is_rejected():
    def target(adjacency=None, *, curvature=None):
        return {}
    with pytest.raises(ExportContractError, match="curvature"):
        check_export_module(_module(target=target))

def test_check_tree_rejects_export_bypass(tmp_path):
    (tmp_path / "v63_export.py").write_text("if model is not None:\n    pass\nclass ExportRQVAE: pass\n")
    with pytest.raises(ExportContractError):
        check_tree(tmp_path)


def test_check_tree_accepts_a_complete_adapter(tmp_path):
    (tmp_path / "v99_export.py").write_text(
        "class ExportRQVAE:\n"
        "    def __init__(self, model=None):\n"
        "        if model is not None:\n"
        "            raise ValueError('plain model rejected')\n"
        "    def export_sid(self, raw_tokens):\n"
        "        return raw_tokens\n"
        "def build_item_sids(raw, target):\n"
        "    return raw\n"
        "def reject_plain_get_indices(model):\n"
        "    raise ValueError('plain')\n")
    assert check_tree(tmp_path)["adapters"] == ["v99_export.py"]


def test_check_tree_rejects_unrejected_model_argument(tmp_path):
    (tmp_path / "v99_export.py").write_text(
        "class ExportRQVAE:\n"
        "    def __init__(self, model=None):\n"
        "        if model is not None:\n"
        "            self.model = model\n"
        "def build_item_sids(raw, target):\n"
        "    return raw\n"
        "def reject_plain_get_indices(model):\n"
        "    raise ValueError('plain')\n")
    with pytest.raises(ExportContractError, match="model="):
        check_tree(tmp_path)


def test_stage2_startup_wires_export_contract_before_freeze():
    source = (REPO / "tools/stage2_runtime/service.py").read_text(encoding="utf-8")
    assert "check_export_contract(tree)" in source
    assert source.index("check_export_contract(tree)") < source.index("freeze_run(")
