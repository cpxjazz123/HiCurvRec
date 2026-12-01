"""Issue #416/#417: the ten-group gate rejects incomplete or inconsistent evidence."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ten_group_gate as gate  # noqa: E402

ARM = "TIGER_2018_letter5_rq"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _build(tmp: Path, *, r10=0.10, trainer=gate.FROZEN_TRAINER, receipt_verified=True,
           receipt_run=None, receipt_gen=None, bad_sid=False, trace=True, mechanism=True,
           metric=True):
    run, gen = "stage2_x", "Amazon_2018_Instruments/Dec-02-2026_00-58-47"
    result = tmp / "results" / "stage2_RQ-VAE" / "_runs" / run / ARM / "result"
    result.mkdir(parents=True)
    sid = result / "item_sids.json"
    sid.write_text("{}")
    (result / "rqvae_best.pth").write_bytes(b"ckpt")
    final = tmp / "results" / "stage3_T5Train" / ARM / "logs" / gen
    final.mkdir(parents=True)
    payload = {} if not metric else {"test_recall@10": r10}
    (final / "test_final.json").write_text(json.dumps(payload))
    if trace:
        (final / "decode_trace.npz").write_bytes(b"t")
    (final / "predictions").mkdir()
    reg = tmp / "results" / "research" / "issue354"
    reg.mkdir(parents=True)
    (reg / "ten_group_evidence.json").write_text(json.dumps({
        "frozen_trainer_sha256": gate.FROZEN_TRAINER,
        "groups": {"1-letter": {"arm": ARM, "stage2_run": run, "generation": gen,
                                "trainer_sha256": trainer, "r2": "184"}},
    }))
    receipt = {"verified": receipt_verified,
               "stage2_run": receipt_run or run, "stage3_generation": receipt_gen or gen,
               "sid_sha256": _sha(sid) if not bad_sid else "0" * 64,
               "checkpoint_sha256": _sha(result / "rqvae_best.pth"),
               "checks": {"trace_matches_test_final": True, "trace_zero_mismatches": True,
                          "sid_collision_below_gate": True, "archive_present": True}}
    (reg / "verified").mkdir()
    (reg / "verified" / f"{ARM}.json").write_text(json.dumps(receipt))
    (reg / "mechanism").mkdir()
    if mechanism:
        (reg / "mechanism" / f"{ARM}.json").write_text(json.dumps({"verified": True}))
    ledger = tmp / "results" / "research" / "issue139"
    ledger.mkdir(parents=True)
    (ledger / "r2_ledger.json").write_text(json.dumps({"184": {"arm": ARM}}))
    return tmp


def _row(repo):
    return next(r for r in gate.evaluate(repo)["groups"] if r["id"] == "1-letter")


def test_valid_receipt_is_verified_success(tmp_path):
    row = _row(_build(tmp_path))
    assert row["status"] == "success" and row["verified"] is True


def test_empty_or_invalid_receipt_is_not_success(tmp_path):
    repo = _build(tmp_path, receipt_verified=False)
    assert _row(repo)["status"] != "success"
    (repo / "results" / "research" / "issue354" / "verified" / f"{ARM}.json").write_text("{not json")
    assert _row(repo)["status"] != "success"


def test_sid_hash_mismatch_is_not_success(tmp_path):
    row = _row(_build(tmp_path, bad_sid=True))
    assert row["status"] == "fail" and "sid-hash-mismatch" in row["reason"]


def test_wrong_trainer_is_not_success(tmp_path):
    row = _row(_build(tmp_path, trainer="0" * 64))
    assert row["status"] == "fail" and "trainer-not-frozen" in row["reason"]


def test_cross_run_mixing_is_not_success(tmp_path):
    row = _row(_build(tmp_path, receipt_gen="Amazon_2018_Instruments/OTHER"))
    assert row["status"] == "fail" and "receipt-run-mismatch" in row["reason"]


def test_missing_metric_or_nan_is_not_success(tmp_path):
    repo = _build(tmp_path, metric=False)
    assert _row(repo)["status"] != "success"
    repo2 = _build(tmp_path / "b", r10=float("nan"))
    assert _row(repo2)["status"] != "success"


def test_masked_admission_is_not_success(tmp_path):
    repo = _build(tmp_path)
    path = repo / "results" / "research" / "issue354" / "verified" / f"{ARM}.json"
    receipt = json.loads(path.read_text())
    receipt["checks"]["sid_collision_below_gate"] = False
    path.write_text(json.dumps(receipt))
    row = _row(repo)
    assert row["status"] == "fail" and "admission-not-allowed" in row["reason"]


def test_one_success_does_not_close(tmp_path):
    verdict = gate.evaluate(_build(tmp_path))
    assert verdict["success"] == 1 and verdict["closeable"] is False
    assert verdict["verdict"] == "in_progress"
