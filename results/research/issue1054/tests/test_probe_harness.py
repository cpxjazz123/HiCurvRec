"""Issue #1054 probe-harness micro self-test (2x2 synthetic, no formal run)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
ISSUE = HERE.parents[1]
ROOT = HERE.parents[4]
TREE = ROOT / "stage2_RQ-VAE/_archive/TIGER_2018_graphm3_geokernel_phase3_sametarget_rq"
sys.path.insert(0, str(TREE))

import gated_target  # noqa: E402
import probe_harness  # noqa: E402


def test_micro_probe_reaches_graph_regime_and_passes(tmp_path):
    receipt = probe_harness.run_probe(
        probe_harness.micro_run_once,
        arm="micro",
        epochs=2,
        ramp_start_epoch=0,
        out_dir=tmp_path,
    )
    assert receipt["passed"] is True
    assert receipt["runs_equal"] is True
    assert receipt["graph_loss_seen"] is True
    assert receipt["formal"] is False
    assert receipt["epochs"] == 2
    assert receipt["ramp_start_epoch"] == 0
    assert (tmp_path / "receipt.json").is_file()
    # The micro receipt must not unlock a production run.
    assert gated_target.load_probe_passed(tmp_path / "receipt.json", "micro") is False


def test_probe_detects_a_divergent_run(tmp_path):
    calls = {"n": 0}

    def run_once(run_dir):
        calls["n"] += 1
        return {
            "losses": [1.0, 0.5] if calls["n"] == 1 else [1.0, 0.6],
            "graph_losses": [0.25, 0.125],
            "sid_sha256": "a" * 64,
            "checkpoint_sha256": "b" * 64,
        }

    receipt = probe_harness.run_probe(
        run_once, arm="micro", epochs=2, ramp_start_epoch=0, out_dir=tmp_path
    )
    assert receipt["passed"] is False
    assert receipt["runs_equal"] is False


def test_probe_detects_missing_graph_loss(tmp_path):
    def run_once(run_dir):
        return {
            "losses": [1.0, 0.5],
            "graph_losses": [0.0, 0.0],
            "sid_sha256": "a" * 64,
            "checkpoint_sha256": "b" * 64,
        }

    receipt = probe_harness.run_probe(
        run_once, arm="micro", epochs=2, ramp_start_epoch=500, out_dir=tmp_path
    )
    assert receipt["passed"] is False
    assert receipt["graph_loss_seen"] is False


def test_formal_receipt_loader(tmp_path):
    path = tmp_path / "formal.json"
    path.write_text(json.dumps({
        "schema": "genrec.issue1054.graph_regime_probe/1",
        "arm": "arm-a",
        "epochs": 520,
        "ramp_start_epoch": 500,
        "formal": True,
        "passed": True,
        "graph_loss_seen": True,
    }) + "\n")
    assert gated_target.load_probe_passed(path, "arm-a") is True
    assert gated_target.load_probe_passed(path, "arm-b") is False
    assert gated_target.load_probe_passed(path, "arm-a", required_epochs=521) is False


def test_micro_receipt_is_not_formal(tmp_path):
    receipt = probe_harness.run_probe(
        probe_harness.micro_run_once,
        arm="micro",
        epochs=2,
        ramp_start_epoch=0,
        out_dir=tmp_path,
    )
    assert receipt["formal"] is False
    assert gated_target.load_probe_passed(
        tmp_path / "receipt.json", "micro", required_epochs=2
    ) is False

def test_checkpoint_tree_hash_is_deterministic_and_sensitive(tmp_path):
    root = tmp_path / "ckpt"
    root.mkdir()
    (root / "a.bin").write_bytes(b"alpha")
    first = probe_harness.hash_checkpoint_tree(root)
    assert first == probe_harness.hash_checkpoint_tree(root)
    (root / "b.bin").write_bytes(b"beta")
    second = probe_harness.hash_checkpoint_tree(root)
    assert second != first
    (root / "a.bin").write_bytes(b"alpha2")
    third = probe_harness.hash_checkpoint_tree(root)
    assert third != second
