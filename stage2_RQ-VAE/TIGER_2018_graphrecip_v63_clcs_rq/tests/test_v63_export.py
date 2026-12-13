"""v63 export adapter, G1 gate, manifest and plain-export regression checks."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
sys.path.insert(0, str(ROOT / "tools/stage2_identity"))

import v63_export as E  # noqa: E402
import v63_target as T  # noqa: E402
import export_check as EC  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (ROOT / "results/stage2_RQ-VAE/_runs/stage2_e470cad7baa2487290563e27dc69d40d/"
           "TIGER_2018_graphrecip_k64_base_rq/result/item_sids.json").is_file()
    or not T.PHASE1_TARGET.is_file()
    or not (ROOT / "assets/behavior_graph_2018/forward.npz").is_file(),
    reason="host v63 graph/Phase-1 assets are not available",
)


def _candidate(path: Path):
    _, _, _, sid = T.load_phase1()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({str(i): [int(v) for v in row] for i, row in enumerate(sid)}, indent=2))
    return path


def test_export_adapter_is_discovered_and_rejects_plain_get_indices():
    adapter = EC._load_export_adapter(TREE)
    assert adapter is not None
    assert hasattr(adapter, "ExportRQVAE")
    assert hasattr(adapter, "build_item_sids")
    assert hasattr(adapter, "reject_plain_get_indices")
    with pytest.raises(ValueError):
        adapter.reject_plain_get_indices(object())


def test_real_plain_rqvae_get_indices_is_rejected():
    import model as M
    import train_rqvae as TR
    plain = M.RQVAE(TR._tokenizer_config(), in_dim=768)
    with pytest.raises(ValueError):
        E.ExportRQVAE(model=plain)
    import torch
    from model import RQVAE
    import train_rqvae as T
    plain = RQVAE(T._tokenizer_config(), in_dim=8)
    with pytest.raises(ValueError):
        E.reject_plain_get_indices(plain)


def test_g1_and_manifest_gate():
    out = ROOT / "results/research/issue1177/g1_manifest_test"
    out.mkdir(parents=True, exist_ok=True)
    sid_path = _candidate(out / "item_sids.json")
    _, _, _, sid = T.load_phase1()
    g1 = E.g1_check(sid, sid)
    assert g1["pass"] and g1["g1_prefix_rows"] == 0 and g1["items"] == 9922
    manifest = E.write_manifest(
        out / "STAGE2_MANIFEST.json",
        target_identity={"target_sha256": "test"},
        raw_tokens=sid,
        sid=sid,
        phase1_sid=sid,
    )
    assert manifest["plain_get_indices_rejected"] is True
    assert manifest["sid_unique"] == manifest["sid_total"] == 9922
    assert E.validate_manifest(out / "STAGE2_MANIFEST.json")["g1"]["pass"] is True


def test_plain_rqvae_get_indices_is_rejected():
    import model as M
    import train_rqvae as T
    plain = M.RQVAE(T._tokenizer_config(), in_dim=768)
    with pytest.raises(ValueError):
        E.reject_plain_get_indices(plain)
