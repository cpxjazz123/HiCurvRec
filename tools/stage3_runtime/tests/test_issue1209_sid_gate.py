"""Issue #1209 hard Stage4 SID gate: collision AND per-layer utilization."""
from __future__ import annotations

import hashlib
import itertools
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools.stage3_runtime import service
from tools.stage3_runtime import sid_quality


def _make_rows(counts: list[int], distinct: int, n_items: int) -> list[list[int]]:
    triples: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    for k in range(max(counts)):
        triple = tuple(k % capacity for capacity in counts)
        if triple not in seen:
            seen.add(triple)
            triples.append(triple)
    if len(triples) > distinct:
        raise AssertionError("cover already exceeds distinct triple target")
    for triple in itertools.product(*(range(capacity) for capacity in counts)):
        if len(triples) >= distinct:
            break
        if triple in seen:
            continue
        seen.add(triple)
        triples.append(triple)
    if len(triples) != distinct:
        raise AssertionError("not enough unique triples for counts %r" % counts)
    rows = [list(triple) for triple in triples]
    while len(rows) < n_items:
        rows.append(list(triples[len(rows) % distinct]))
    return rows


def _fixture(root: Path, rows: list[list[int]], capacity: int = 256,
             layers: int = 3, dim: int = 4, diag=None,
             extra_state: dict | None = None, seed: int = 0):
    root.mkdir(parents=True, exist_ok=True)
    if diag is None:
        diag = [1000 + index for index in range(len(rows))]
    payload = {str(index): list(row) + [int(diag[index])]
               for index, row in enumerate(rows)}
    sid = root / "item_sids.json"
    sid.write_text(json.dumps(payload), encoding="utf-8")
    rng = np.random.RandomState(seed)
    embeddings = rng.randn(len(rows), dim).astype("float32")
    emb_path = root / "embeddings.npy"
    np.save(emb_path, embeddings)
    state = {"encoder.mlp.0.weight": torch.eye(dim)}
    for level in range(layers):
        state[f"rq.vq_layers.{level}.embed.weight"] = (
            torch.arange(capacity * dim, dtype=torch.float32).reshape(capacity, dim) * 0.01)
    if extra_state:
        state.update(extra_state)
    checkpoint = root / "rqvae_best.pth"
    torch.save({"state_dict": state}, checkpoint)
    return sid, checkpoint, emb_path


def _evaluate(root: Path, counts: list[int], distinct: int, n_items: int,
              capacity: int = 256, layers: int = 3):
    rows = _make_rows(counts, distinct, n_items)
    sid, checkpoint, emb = _fixture(root, rows, capacity=capacity, layers=layers)
    return sid_quality.evaluate(sid, embeddings_path=emb, checkpoint_path=checkpoint)


@pytest.mark.parametrize(
    "case,collapse,counts,n_items,fail_layer",
    [
        ("all_pass", 0.39, [128, 128, 128], 500, None),
        ("overall_boundary", 0.40, [128, 128, 128], 500, None),
        ("layer1_low", 0.19, [127, 256, 256], 600, 1),
        ("layer2_low", 0.19, [256, 127, 256], 600, 2),
        ("layer3_low", 0.19, [256, 256, 127], 600, 3),
        ("issue1207", 1.0 - 8001 / 9922, [3, 249, 256], 9922, 1),
    ],
)
def test_issue1209_required_gate_table(tmp_path, case, collapse, counts, n_items, fail_layer):
    distinct = round((1.0 - collapse) * n_items)
    verdict = _evaluate(tmp_path / case, counts, distinct, n_items)
    assert verdict["collision"] == pytest.approx(collapse, abs=1e-6)
    assert verdict["overall_collapse"] == pytest.approx(collapse, abs=1e-6)
    assert [layer["used"] for layer in verdict["layers"]] == counts
    if case == "all_pass":
        assert verdict["allow"] is True, verdict["reason"]
        assert verdict["final_status"] == "PASS"
        assert all(layer["passed"] for layer in verdict["layers"])
    elif case == "overall_boundary":
        assert verdict["allow"] is False
        assert verdict["final_status"] == "FAIL"
        assert "0.40" in verdict["reason"]
        assert all(layer["passed"] for layer in verdict["layers"])
    else:
        assert verdict["allow"] is False
        assert verdict["final_status"] == "FAIL"
        assert verdict["layers"][fail_layer - 1]["passed"] is False
        assert "layer %d utilization" % fail_layer in verdict["reason"]
        assert "overall collapse %.6f" % collapse in verdict["reason"]
        assert "fix:" in verdict["reason"]


def test_odd_capacity_and_two_layers(tmp_path):
    good = _evaluate(tmp_path / "good", [3, 3], 6, 8, capacity=5, layers=2)
    assert good["allow"] is True, good["reason"]
    assert [layer["capacity"] for layer in good["layers"]] == [5, 5]
    assert [layer["min_required"] for layer in good["layers"]] == [3, 3]
    assert [layer["used"] for layer in good["layers"]] == [3, 3]
    bad = _evaluate(tmp_path / "bad", [2, 3], 6, 8, capacity=5, layers=2)
    assert bad["allow"] is False
    assert bad["layers"][0]["used"] == 2
    assert bad["layers"][0]["passed"] is False
    assert bad["layers"][1]["passed"] is True


def test_fourth_disambiguation_column_is_not_a_quantization_layer(tmp_path):
    rows = _make_rows([2, 2, 2], 4, 4)
    sid, checkpoint, emb = _fixture(
        tmp_path / "diag", rows, capacity=4, layers=3,
        diag=[10**12, 0, 7, 999999999])
    verdict = sid_quality.evaluate(sid, embeddings_path=emb, checkpoint_path=checkpoint)
    assert verdict["allow"] is True, verdict["reason"]
    assert len(verdict["layers"]) == 3
    assert [layer["used"] for layer in verdict["layers"]] == [2, 2, 2]
    assert verdict["collision"] == 0.0


def test_per_layer_counts_not_cumulative_prefix_counts(tmp_path):
    rows = _make_rows([2, 3, 2], 6, 8)
    sid, checkpoint, emb = _fixture(tmp_path / "prefix", rows, capacity=4, layers=3)
    verdict = sid_quality.evaluate(sid, embeddings_path=emb, checkpoint_path=checkpoint)
    # Per-layer distinct counts are 2/3/2; cumulative prefixes are larger.
    assert [layer["used"] for layer in verdict["layers"]] == [2, 3, 2]
    assert all(layer["passed"] for layer in verdict["layers"])
    assert verdict["allow"] is True, verdict["reason"]


def test_missing_invalid_empty_and_unknown_capacity_fail_closed(tmp_path):
    missing = sid_quality.evaluate(tmp_path / "absent" / "item_sids.json")
    assert missing["allow"] is False and "missing" in missing["reason"].lower()

    empty_sid = tmp_path / "empty" / "item_sids.json"
    empty_sid.parent.mkdir()
    empty_sid.write_text("{}", encoding="utf-8")
    empty = sid_quality.evaluate(empty_sid)
    assert empty["allow"] is False

    rows = _make_rows([2, 2, 2], 4, 4)
    sid, checkpoint, emb = _fixture(tmp_path / "bad_width", rows, capacity=4, layers=3)
    payload = json.loads(sid.read_text(encoding="utf-8"))
    payload["0"] = payload["0"][:-1]
    sid.write_text(json.dumps(payload), encoding="utf-8")
    bad_width = sid_quality.evaluate(sid, embeddings_path=emb, checkpoint_path=checkpoint)
    assert bad_width["allow"] is False

    bad_rows = [list(row) for row in rows]
    bad_rows[0][0] = 4  # capacity is 4, valid 0..3
    bad_sid, bad_ckpt, bad_emb = _fixture(
        tmp_path / "illegal", bad_rows, capacity=4, layers=3)
    illegal = sid_quality.evaluate(bad_sid, embeddings_path=bad_emb, checkpoint_path=bad_ckpt)
    assert illegal["allow"] is False
    assert "layer 1" in illegal["reason"] and "outside valid range" in illegal["reason"]

    # A checkpoint that has no quantisation tables cannot establish capacities.
    clean_sid, _, clean_emb = _fixture(
        tmp_path / "clean", rows, capacity=4, layers=3)
    torch.save(
        {"state_dict": {"encoder.mlp.0.weight": torch.eye(4)}},
        tmp_path / "no_tables.pth")
    missing_tables = sid_quality.evaluate(
        clean_sid, embeddings_path=clean_emb,
        checkpoint_path=tmp_path / "no_tables.pth")
    assert missing_tables["allow"] is False
    assert "codebook" in missing_tables["reason"].lower()


def test_nonfinite_and_missing_artifacts_fail_closed(tmp_path):
    rows = _make_rows([2, 2, 2], 4, 4)
    sid, checkpoint, emb = _fixture(tmp_path / "nonfinite", rows, capacity=4, layers=3)
    np.save(emb, np.full((4, 4), np.nan, dtype="float32"))
    bad = sid_quality.evaluate(sid, embeddings_path=emb, checkpoint_path=checkpoint)
    assert bad["allow"] is False
    assert ("non-finite" in bad["reason"]
            or "vector measurement unavailable" in bad["reason"])

    rows2 = _make_rows([2, 2, 2], 4, 4)
    sid2, checkpoint2, emb2 = _fixture(tmp_path / "missing_emb", rows2, capacity=4, layers=3)
    missing_emb = sid_quality.evaluate(
        sid2, embeddings_path=tmp_path / "no.npy", checkpoint_path=checkpoint2)
    assert missing_emb["allow"] is False and "embeddings missing" in missing_emb["reason"]

    missing_ckpt = sid_quality.evaluate(
        sid2, embeddings_path=emb2, checkpoint_path=tmp_path / "absent.pth")
    assert missing_ckpt["allow"] is False and "checkpoint missing" in missing_ckpt["reason"]


def test_gate_receipt_is_bound_to_sid_and_checkpoint_and_old_receipts_revalidate(
        tmp_path, monkeypatch):
    sid = tmp_path / "item_sids.json"
    checkpoint = tmp_path / "rqvae_best.pth"
    sid.write_text('{"0":[0,0,0,0]}', encoding="utf-8")
    checkpoint.write_bytes(b"checkpoint-v1")
    receipt = tmp_path / "receipt.json"

    monkeypatch.setattr(service.sid_quality_module, "gate_receipt_path",
                        lambda _sid: receipt)
    written = {}

    def fake_write(_sid, verdict):
        written["verdict"] = verdict
        receipt.write_text(json.dumps(verdict), encoding="utf-8")
        return receipt

    monkeypatch.setattr(service.sid_quality_module, "write_gate_receipt", fake_write)
    calls = []

    def fake_quality(_sid, waive_collision=False):
        calls.append(bool(waive_collision))
        sid_digest = hashlib.sha256(sid.read_bytes()).hexdigest()
        cp_digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        return {
            "schema": sid_quality.GATE_SCHEMA,
            "gate_version": sid_quality.GATE_VERSION,
            "sid_sha256": sid_digest,
            "checkpoint_sha256": cp_digest,
            "layers": [{"layer": 1, "used": 128, "capacity": 256,
                        "utilization": 0.5, "min_required": 128, "passed": True}],
            "allow": True,
            "final_status": "PASS",
            "overall_collapse": 0.2,
            "collision": 0.2,
            "reason": "ok",
        }

    monkeypatch.setattr(service, "stage3_sid_quality", fake_quality)
    first = service._sid_quality_with_receipt(sid)
    assert first["allow"] is True and first["receipt_reused"] is False
    assert len(calls) == 1
    second = service._sid_quality_with_receipt(sid)
    assert second["receipt_reused"] is True and len(calls) == 1

    # An old receipt that only records PASS/collision is not trusted.
    receipt.write_text(json.dumps({"gate_version": "old", "allow": True,
                                   "collision": 0.2}), encoding="utf-8")
    third = service._sid_quality_with_receipt(sid)
    assert third["receipt_reused"] is False and len(calls) == 2
    assert "layers" in json.loads(receipt.read_text(encoding="utf-8"))

    # Changing SID bytes invalidates the receipt binding.
    sid.write_text('{"0":[0,0,0,1]}', encoding="utf-8")
    fourth = service._sid_quality_with_receipt(sid)
    assert fourth["receipt_reused"] is False and len(calls) == 3

    # Changing checkpoint bytes also invalidates the binding.
    checkpoint.write_bytes(b"checkpoint-v2")
    fifth = service._sid_quality_with_receipt(sid)
    assert fifth["receipt_reused"] is False and len(calls) == 4


def test_cli_write_receipt_emits_traceable_verdict(tmp_path, monkeypatch, capsys):
    fake_verdict = {
        "schema": sid_quality.GATE_SCHEMA,
        "gate_version": sid_quality.GATE_VERSION,
        "allow": False,
        "reason": "overall collapse 0.400000 (limit < 0.40)",
    }
    receipt = tmp_path / "receipt.json"
    monkeypatch.setattr(sid_quality, "evaluate", lambda *_args, **_kwargs: dict(fake_verdict))
    monkeypatch.setattr(sid_quality, "write_gate_receipt",
                        lambda _sid, verdict: (receipt.write_text(json.dumps(verdict)),
                                               receipt)[1])
    code = sid_quality.main(["sid_quality", "item_sids.json", "--write-receipt"])
    assert code == 0
    output = json.loads(capsys.readouterr().out.strip())
    assert output["receipt_path"] == str(receipt)
    assert receipt.is_file()


def test_stage4_entry_refuses_1207_before_spawning_t5(monkeypatch):
    base = ROOT / "results" / "stage2_RQ-VAE"
    folder = Path(tempfile.mkdtemp(prefix="issue1209_1207_", dir=base))
    rows = _make_rows([3, 249, 256], 8001, 9922)
    payload = {str(i): list(row) + [1000 + i] for i, row in enumerate(rows)}
    sid = folder / "item_sids.json"
    sid.write_text(json.dumps(payload), encoding="utf-8")
    state = {"encoder.mlp.0.weight": torch.eye(768)}
    for level in range(3):
        state[f"rq.vq_layers.{level}.embed.weight"] = torch.zeros(256, 768)
    torch.save({"state_dict": state}, folder / "rqvae_best.pth")
    spawned = []
    real_popen = subprocess.Popen

    def guarded_popen(args, *pargs, **kwargs):
        command = args if isinstance(args, (list, tuple)) else [str(args)]
        if any("sid_quality" in str(part) for part in command):
            return real_popen(args, *pargs, **kwargs)
        spawned.append(args)
        raise AssertionError("T5 process must not be spawned for a failed gate")

    monkeypatch.setattr(service, "stage3_export_gate",
                        lambda *a, **k: {"allow": True, "state": "STUB"})
    monkeypatch.setattr(service, "assert_clean_expected_sha",
                        lambda repo, sha: {"locked": True})
    monkeypatch.setattr(service.subprocess, "Popen", guarded_popen)
    try:
        result = service.tool_stage3_start(str(sid), expected_sha="a" * 40)
    finally:
        shutil.rmtree(folder)
    assert result["started"] is False
    assert not spawned
    assert result["sid_quality"]["overall_collapse"] == pytest.approx(0.193610, abs=1e-5)
    assert result["sid_quality"]["layers"][0]["used"] == 3
    assert result["sid_quality"]["layers"][0]["capacity"] == 256
    assert "layer 1 utilization" in result["refused"]
    assert "fix:" in result["refused"]


def test_stage4_entry_allows_t5_only_after_gate_allows(tmp_path, monkeypatch):
    base = ROOT / "results" / "stage2_RQ-VAE"
    folder = Path(tempfile.mkdtemp(prefix="issue1209_pass_", dir=base))
    sid = folder / "item_sids.json"
    sid.write_text('{"0":[0,0,0,768]}', encoding="utf-8")
    (folder / "rqvae_best.pth").write_bytes(b"checkpoint")
    verdict = {
        "schema": sid_quality.GATE_SCHEMA,
        "gate_version": sid_quality.GATE_VERSION,
        "allow": True,
        "final_status": "PASS",
        "reason": "collision 0.1000 < 0.40; all 3 layers meet utilization >= 0.50",
        "collision": 0.1,
        "overall_collapse": 0.1,
        "layers": [
            {"layer": 1, "used": 128, "capacity": 256, "utilization": 0.5,
             "min_required": 128, "passed": True},
            {"layer": 2, "used": 256, "capacity": 256, "utilization": 1.0,
             "min_required": 128, "passed": True},
            {"layer": 3, "used": 256, "capacity": 256, "utilization": 1.0,
             "min_required": 128, "passed": True},
        ],
    }
    calls = []

    class Child:
        pid = 424242

    def fake_popen(cmd, *args, **kwargs):
        calls.append(cmd)
        return Child()

    monkeypatch.setattr(service, "stage3_export_gate",
                        lambda *a, **k: {"allow": True, "state": "STUB", "manifest": None})
    monkeypatch.setattr(service, "assert_clean_expected_sha",
                        lambda repo, sha: {"locked": True})
    monkeypatch.setattr(service, "stage3_sid_quality",
                        lambda *a, **k: dict(verdict))
    monkeypatch.setattr(service, "frozen_protocol_check", lambda: {"ok": True})
    monkeypatch.setattr(service, "probe_gpu_layout",
                        lambda: {"mode": "single", "visible": 1})
    monkeypatch.setattr(service, "stage3_supports_single_gpu", lambda: True)
    monkeypatch.setattr(service, "stage3_launch_decision", lambda probe: None)
    monkeypatch.setattr(service, "stage3_processes", lambda: [])
    monkeypatch.setattr(service, "write_stage3_harness",
                        lambda *a, **k: folder / "run_stage4.py")
    monkeypatch.setattr(service, "save_state", lambda *a, **k: None)
    monkeypatch.setattr(service, "RESULT3_ROOT", tmp_path / "results3")
    monkeypatch.setattr(service, "HARNESS_DIR", tmp_path / "harness")
    monkeypatch.setattr(service.subprocess, "Popen", fake_popen)
    monkeypatch.setattr("tools.stage2_runtime.run_workspace.require_formal_sid",
                        lambda *a, **k: None)
    try:
        result = service.tool_stage3_start(str(sid), expected_sha="a" * 40)
    finally:
        shutil.rmtree(folder)
    assert result["started"] is True, result
    assert len(calls) == 1
    assert result["sid_quality"]["allow"] is True


def test_stage2_completion_writes_sid_gate_receipt(tmp_path, monkeypatch):
    from tools.stage2_runtime import service as stage2_service
    sid = tmp_path / "item_sids.json"
    sid.write_text('{"0":[0,0,0,768]}', encoding="utf-8")
    receipt = tmp_path / "receipt.json"
    monkeypatch.setattr(sid_quality, "gate_receipt_path", lambda _sid: receipt)
    seen = {}

    class Done:
        returncode = 0

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        seen["kwargs"] = kwargs
        return Done()

    monkeypatch.setattr(stage2_service.subprocess, "run", fake_run)
    got_receipt, code = stage2_service._write_sid_gate_receipt_for_sid(
        sid, "/path/to/python")
    assert got_receipt == str(receipt)
    assert code == 0
    assert "--write-receipt" in seen["cmd"]
    assert "tools.stage3_runtime.sid_quality" in seen["cmd"]
    assert seen["cmd"][-2] == str(sid)


def test_frozen_stage4_launcher_requires_verified_receipt(tmp_path, monkeypatch):
    from tools.stage3_runtime import frozen_run
    sid = tmp_path / "item_sids.json"
    sid.write_text('{"0":[0,0,0,0]}', encoding="utf-8")
    monkeypatch.setattr(frozen_run, "SID", sid)
    with pytest.raises(SystemExit) as exc:
        frozen_run._require_gate_receipt()
    assert "gate" in str(exc.value).lower() or "receipt" in str(exc.value).lower()
