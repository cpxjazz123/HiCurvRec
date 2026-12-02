"""Issue #447: the gate accepts a refusal only with the matching arm/run/SID."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

GATE = Path(__file__).resolve().parents[4] / "results/research/issue354/ten_group_gate.py"
ARM = "TIGER_2018_r3b_rq"
RUN = "stage2_run_1"
SID = b'{"0": [1, 2, 3, 0]}'


def _gate():
    spec = importlib.util.spec_from_file_location("gate", GATE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _repo(tmp_path, refusal):
    root = tmp_path / "repo"
    evidence = {"groups": {"7-r3": {"arm": ARM, "stage2_run": RUN, "generation": None,
                                    "trainer_sha256": None, "r2": None}}}
    (root / "results/research/issue354/refusals").mkdir(parents=True)
    (root / "results/research/issue354/ten_group_evidence.json").write_text(json.dumps(evidence))
    result = root / "results/stage2_RQ-VAE/_runs" / RUN / ARM / "result"
    result.mkdir(parents=True)
    (result / "item_sids.json").write_bytes(SID)
    (root / "results/research/issue354/refusals" / f"{ARM}.json").write_text(json.dumps(refusal))
    return root


def _row(root):
    gate = _gate()
    result = gate.evaluate(root)
    return next(r for r in result["groups"] if r["id"] == "7-r3")


def test_matching_refusal_is_refused(tmp_path):
    receipt = {"arm": ARM, "run": RUN,
               "sid_sha256": hashlib.sha256(SID).hexdigest(),
               "admission": {"allow": False, "reason": "collision 0.99"}}
    row = _row(_repo(tmp_path, receipt))
    assert row["status"] == "refused" and row["reason"].startswith("stage2-refused")


def test_wrong_arm_run_or_sid_is_a_conflict(tmp_path):
    cases = {
        "refusal-arm-mismatch": {"arm": "other", "run": RUN,
                                 "sid_sha256": hashlib.sha256(SID).hexdigest()},
        "refusal-run-mismatch": {"arm": ARM, "run": "other",
                                 "sid_sha256": hashlib.sha256(SID).hexdigest()},
        "refusal-sid-mismatch": {"arm": ARM, "run": RUN, "sid_sha256": "0" * 64},
        "refusal-unverifiable": {"arm": ARM, "run": RUN, "sid_sha256": None},
    }
    for expected, receipt in cases.items():
        receipt["admission"] = {"allow": False, "reason": "collision 0.99"}
        row = _row(_repo(tmp_path / expected, receipt))
        assert row["status"] == "fail", expected
        assert expected in row["conflicts"], (expected, row["conflicts"])


def test_directory_layout_requires_the_registered_artifact_dir(tmp_path):
    root = _repo(tmp_path, {"arm": ARM, "run": RUN, "sid_sha256": None,
                            "admission": {"allow": False, "reason": "collision"},
                            "artifact_dir": "results/stage2_RQ-VAE/other_dir"})
    row = _row(root)
    assert row["status"] == "fail"
    assert "refusal-unverifiable" in row["conflicts"]


def test_directory_layout_with_matching_artifact_dir(tmp_path):
    root = _repo(tmp_path, {"arm": ARM, "run": RUN, "sid_sha256": None,
                            "admission": {"allow": False, "reason": "collision"}})
    receipt = {"arm": ARM, "run": RUN,
               "sid_sha256": hashlib.sha256(SID).hexdigest(),
               "admission": {"allow": False, "reason": "collision"},
               "artifact_dir": f"results/stage2_RQ-VAE/_runs/{RUN}/{ARM}/result"}
    (root / "results/research/issue354/refusals" / f"{ARM}.json").write_text(json.dumps(receipt))
    row = _row(root)
    assert row["status"] == "refused"


def test_allow_true_receipt_is_not_a_refusal(tmp_path):
    receipt = {"arm": ARM, "run": RUN,
               "sid_sha256": hashlib.sha256(SID).hexdigest(),
               "admission": {"allow": True}}
    row = _row(_repo(tmp_path, receipt))
    assert row["status"] != "refused"
