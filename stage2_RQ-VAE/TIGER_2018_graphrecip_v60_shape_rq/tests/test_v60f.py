"""Issue #1154: frozen-L1 export, manifest and accumulation regression tests."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
sys.path.insert(0, str(TREE))

import train_rqvae as T  # noqa: E402
import v60_export as VX  # noqa: E402
import half_split as HS  # noqa: E402
from tools.stage2_identity import export_check  # noqa: E402


def test_singlecard_microbatch_accumulates_to_global_4096():
    assert T.BATCH_SIZE_PER_RANK == 1024
    assert T.GLOBAL_BATCH_SIZE == 4096
    assert T.accumulation_steps(1) == 4
    assert T.accumulation_steps(2) == 2
    assert T.accumulation_steps(4) == 1
    assert T.BATCH_SIZE_PER_RANK * 1 * T.accumulation_steps(1) == 4096
    assert T.optimizer_step_due(2, 10, 4) is False
    assert T.optimizer_step_due(3, 10, 4) is True
    assert T.optimizer_step_due(9, 10, 4) is True
    source = (TREE / "train_rqvae.py").read_text()
    assert "(total / accum).backward()" in source
    assert "optimizer.step()" in source


def test_frozen_l1_assertion_accepts_phase1_and_rejects_rewrite():
    l1 = VX.phase1_l1()
    good = np.column_stack([l1, np.zeros_like(l1), np.zeros_like(l1), np.zeros_like(l1)])
    audit = VX.assert_frozen_l1(good)
    assert audit["l1_mismatches"] == 0
    assert audit["phase1_sid_sha256"] == VX.PHASE1_SID_SHA
    bad = good.copy()
    bad[0, 0] = (int(bad[0, 0]) + 1) % 256
    with pytest.raises(RuntimeError, match="frozen-L1 export assertion failed"):
        VX.assert_frozen_l1(bad)


def test_manifest_pair_covers_sid_and_stage2_changed_zero(tmp_path):
    phase1 = json.loads(VX.PHASE1_SID.read_text())
    sid_path = tmp_path / "result" / "item_sids.json"
    sid_path.parent.mkdir(parents=True)
    sid_path.write_text(json.dumps(phase1), encoding="utf-8")
    (tmp_path / "src" / "model").mkdir(parents=True)
    (tmp_path / "src" / "model" / "dummy.py").write_text("# frozen\n", encoding="utf-8")
    source = tmp_path / "train_rqvae.py"
    source.write_text("# source\n", encoding="utf-8")
    manifest = VX.write_manifest(sid_path.parent, sid_path, source_files=(source,))
    assert manifest["stage2_changed"] == 0
    assert manifest["frozen_l1"]["l1_mismatches"] == 0
    assert (sid_path.parent / "STAGE2_MANIFEST.sha256").read_text().strip()
    assert VX.validate_manifest(sid_path.parent, sid_path)["sid_sha256"] == VX._sha(sid_path)
    payload = json.loads((sid_path.parent / "STAGE2_MANIFEST.json").read_text())
    payload["stage2_changed"] = 1
    (sid_path.parent / "STAGE2_MANIFEST.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="sha256 does not match"):
        VX.validate_manifest(sid_path.parent, sid_path)


def test_real_rewritten_v60e_table_fails_manifest_assertion(tmp_path):
    final_sid = ROOT / "results/stage2_RQ-VAE/_runs/stage2_87a13b832eca4cce953802efa8f08898/TIGER_2018_graphrecip_v60_shape_rq/result/item_sids.json"
    if not final_sid.is_file():
        pytest.skip("host-local v60e final SID is unavailable")
    sid_path = tmp_path / "result" / "item_sids.json"
    sid_path.parent.mkdir(parents=True)
    sid_path.write_text(final_sid.read_text(), encoding="utf-8")
    with pytest.raises(RuntimeError, match="frozen-L1 export assertion failed"):
        VX.write_manifest(sid_path.parent, sid_path, source_files=(final_sid,))


def test_generic_get_indices_is_rejected_by_failfast():
    checkpoint = ROOT / "results/stage2_RQ-VAE/_runs/stage2_87a13b832eca4cce953802efa8f08898/TIGER_2018_graphrecip_v60_shape_rq/result/rqvae_best.pth"
    if not checkpoint.is_file():
        pytest.skip("host-local v60e checkpoint is unavailable")
    import torch
    from model import RQVAE
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = RQVAE(T._tokenizer_config(), in_dim=768)
    model.load_state_dict(payload["state_dict"], strict=False)
    model.eval()
    vectors = torch.from_numpy(np.load(ROOT / "stage1_GeneEmbedding/output_2018/sentence_t5.npy").astype(np.float32))
    with torch.no_grad():
        generic = model.get_indices(vectors).cpu().numpy().astype(np.int64)
    with pytest.raises(RuntimeError, match="frozen-L1 export assertion failed"):
        VX.assert_frozen_l1(generic)


def test_export_check_finds_tree_adapter_but_not_for_generic_tree(tmp_path):
    adapter = export_check._load_export_adapter(TREE)
    assert adapter is not None and hasattr(adapter, "ExportRQVAE")
    assert export_check._load_export_adapter(tmp_path) is None


def test_half_split_pure_query_and_underpowered_status():
    arm = np.asarray([0, 0, 0, 1, 1, 1], dtype=np.int64)
    triplets = np.asarray([[0, 1, 2], [3, 4, 5], [0, 3, 1]], dtype=np.int64)
    pred = np.asarray([[0, 1, 2, 0], [1, 2, 3, 0], [0, 3, 1, 0]], dtype=np.int64)
    report = HS.pure_query_report(pred, pred, triplets, arm)
    assert report["pure_queries"] == 2
    assert report["status"] == "OK"
    assert report["arms"]["true"]["L2"] == 1
    assert report["arms"]["permuted"]["L2"] == 1
    assert report["net_L2_hits"] == 0
    under = HS.pure_query_report(pred, pred, triplets, arm, min_pure=0.9)
    assert under["status"] == "ATTRIBUTION_UNDERPOWERED"


def test_trainer_wires_failfast_and_manifest():
    source = (TREE / "train_rqvae.py").read_text()
    assert "VX.assert_frozen_l1(sid)" in source
    assert "VX.write_manifest(RESULT_DIR, OUTPUT_JSON" in source
    export_source = (TREE / "v60_export.py").read_text()
    assert "W.forward_v60" in export_source
    assert "validate_manifest" in export_source
