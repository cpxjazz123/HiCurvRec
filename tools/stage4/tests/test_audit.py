"""Stage4 audit contract tests (issue owner request: check every accepted run)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.stage4 import audit as A  # noqa: E402

ARM = "TIGER_test_rq"
GEN = "Gen1"
N = 4


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, bytes):
        path.write_bytes(data)
    else:
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def _trace_arrays() -> dict:
    return {
        "global_row": np.arange(N, dtype=np.int64),
        "target_item": np.arange(N, dtype=np.int64),
        "target_sid": np.array([[i + 1, 1, 1, 1] for i in range(N)], dtype=np.int64),
        "item_rank": np.array([0, 1, -1, 5], dtype=np.int64),
        "hit": np.array([1, 1, 0, 0], dtype=np.int64),
        "L1_rank": np.zeros(N, dtype=np.int64),
        "L2_rank": np.zeros(N, dtype=np.int64),
        "L3_rank": np.zeros(N, dtype=np.int64),
        "L1_survived": np.ones(N, dtype=bool),
        "L2_survived": np.ones(N, dtype=bool),
        "L3_survived": np.ones(N, dtype=bool),
        "sid_in_final": np.array([1, 1, 0, 0], dtype=np.int64),
        "sid_final_rank": np.array([0, 1, -1, -1], dtype=np.int64),
        "forced_hit": np.zeros(N, dtype=np.int64),
    }


def make_run(tmp_path: Path, batch_size: int = 4096) -> tuple[Path, Path]:
    arm_dir = tmp_path / "results/stage3_T5Train" / ARM
    gen = arm_dir / "logs/Amazon_2018_Instruments" / GEN
    sid = tmp_path / "results/stage2_RQ-VAE/_runs/run1" / ARM / "result/item_sids.json"
    s2ckpt = sid.parent / "rqvae_best.pth"
    export = sid.parent / "export_manifest.json"
    binding = sid.parent / "archive_binding.json"
    _write(sid, {str(i): [i, 0, 0, 0, 0] for i in range(N)})
    target_rel = "results/research/curvature_gain/test_target.npz"
    target_sha = "a" * 64
    target_digest = "b" * 64
    target_rule = "test.target.v1"
    (tmp_path / "stage2_RQ-VAE" / ARM).mkdir(parents=True, exist_ok=True)
    (tmp_path / "stage2_RQ-VAE" / ARM / "graphcoord.py").write_text(
        "TARGET_REL = ('results', 'research', 'curvature_gain', 'test_target.npz')\n"
        "TARGET_SHA256 = %r\nTARGET_DIGEST = %r\nTARGET_RULE_ID = %r\n"
        % (target_sha, target_digest, target_rule), encoding="utf-8")
    _write(tmp_path / "results/stage2_RQ-VAE" / ARM / "stage2_metrics" / f"{sha(sid)}.json",
           {"sid_sha256": sha(sid), "sid_path": str(sid),
            "graph_target": {"path": target_rel, "sha256": target_sha,
                             "content_digest": target_digest, "rule_id": target_rule}})
    _write(s2ckpt, b"stage2-checkpoint")
    _write(export, {"schema": "test/export"})
    _write(binding, {"schema": "test/binding"})
    ckpt = arm_dir / "ckpt/Amazon_2018_Instruments" / GEN / "HG_Rec_best.pth"
    _write(ckpt, b"stage3-checkpoint")
    pred_dir = gen / "predictions"
    rows = []
    for i in range(N):
        rank = [0, 1, None, 5][i]
        rows.append({
            "global_row": i, "target_item": i, "target_sid": [i + 1, 1, 1, 1],
            "target_rank": rank, "checkpoint_sha256": sha(ckpt),
        })
    pred = _write(pred_dir / "rank0.jsonl", "")
    pred.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    _write(gen / "HG_Rec.log", "Epoch 150/150 train_loss=1.0\n")
    _write(gen / "training_metrics.jsonl", "")
    (gen / "training_metrics.jsonl").write_text(
        "\n".join(json.dumps({"event": "train", "epoch": e, "loss": 1.0}) for e in (149, 150)) + "\n",
        encoding="utf-8")
    final = {
        "best_checkpoint": str(ckpt), "predictions": str(pred), "n_eval": N,
        "test_recall@5": 0.5, "test_recall@10": 0.5, "test_ndcg@5": 0.5, "test_ndcg@10": 0.5,
        "sid_path": str(sid), "sid_sha256": sha(sid),
        "stage2_checkpoint": str(s2ckpt), "stage2_checkpoint_sha256": sha(s2ckpt),
        "stage2_export_manifest": str(export), "stage2_export_manifest_sha256": sha(export),
        "archive_binding": str(binding), "archive_binding_sha256": sha(binding),
        "stage2_run_id": "run1", "stage2_source_tree": str(sid.parent),
        "stage3_run_id": str(gen), "stage3_trainer_sha256": "0" * 64,
        "stage3_world_size": 1, "stage3_completed_epochs": 150,
        "stage3_checkpoint_sha256": sha(ckpt),
        "stage3_input_config": {"batch_size": batch_size, "infer_size": 512, "num_epochs": 150,
                                "seed": 42, "beam_size": 20},
    }
    _write(gen / "test_final.json", final)
    trace_dir = gen / "decode_trace_shards"
    trace_dir.mkdir(parents=True, exist_ok=True)
    arrays = _trace_arrays()
    np.savez(trace_dir / "rank0.npz", **arrays)
    identity = {
        "schema": "genrec.decode_trace.identity/1", "rank": 0, "run_id": str(gen),
        "generation": str(gen), "checkpoint_sha256": sha(ckpt), "sid_sha256": sha(sid),
        "world_size": 1, "batch_size_per_rank": batch_size, "gradient_accumulation": 1,
        "global_batch_size": batch_size, "epochs": 150, "seed": 42, "beam_size": 20,
        "shard_sha256": sha(trace_dir / "rank0.npz"),
    }
    _write(trace_dir / "rank0.identity.json", identity)
    _write(gen / "decode_trace_manifest.json", {
        "schema": "genrec.decode_trace.manifest/1", "run_id": str(gen), "generation": str(gen),
        "sid_sha256": sha(sid), "checkpoint_sha256": sha(ckpt), "world_size": 1,
        "batch_size_per_rank": batch_size, "gradient_accumulation": 1, "global_batch_size": batch_size,
        "epochs": 150, "seed": 42, "beam_size": 20,
        "shards": {"rank0.npz": sha(trace_dir / "rank0.npz")},
    })
    summary = {"rows": N, "r10": 0.5, "rank_mismatches": 0}
    merged = dict(arrays)
    merged["identity_json"] = np.array(json.dumps({
        "schema": "genrec.decode_trace/1", "sid_sha256": sha(sid),
        "checkpoint_sha256": sha(ckpt), "rows": N, "r10": 0.5, "rank_mismatches": 0,
    }))
    merged["summary_json"] = np.array(json.dumps(summary))
    np.savez_compressed(gen / "decode_trace.npz", **merged)
    return gen, ckpt


def test_valid_run_passes(tmp_path):
    make_run(tmp_path)
    result = A.audit(repo_root=tmp_path, include_passing=True)
    assert result["counts"] == {"PASS": 1, "INCOMPLETE": 0, "FAIL": 0}
    assert result["runs"][0]["verdict"] == "PASS"
    assert result["runs"][0]["mode"] == "single-gpu"
    # Missing train_end/test is WARN-level in the verdict but still blocks archive.
    assert result["runs"][0]["archive_ready"] is False
    assert any(issue["check"] == "metrics_final_event" and issue["status"] == "WARN"
               for issue in result["runs"][0]["issues"])
    assert Path(result["report_path"]).is_file()


def test_complete_metrics_stream_is_archive_ready(tmp_path):
    gen, _ = make_run(tmp_path)
    with (gen / "training_metrics.jsonl").open("a") as handle:
        handle.write(json.dumps({"event": "train_end", "epoch": 150}) + "\n")
    result = A.audit(repo_root=tmp_path, include_passing=True)
    assert result["counts"] == {"PASS": 1, "INCOMPLETE": 0, "FAIL": 0}
    assert result["runs"][0]["archive_ready"] is True


def test_log_line_does_not_replace_terminal_event(tmp_path):
    gen, _ = make_run(tmp_path)
    assert "Epoch 150/150" in (gen / "HG_Rec.log").read_text()
    result = A.audit(repo_root=tmp_path, include_passing=True)
    assert result["runs"][0]["archive_ready"] is False


def test_missing_merged_trace_is_incomplete(tmp_path):
    gen, _ = make_run(tmp_path)
    (gen / "decode_trace.npz").unlink()
    result = A.audit(repo_root=tmp_path, include_passing=True)
    assert result["counts"]["INCOMPLETE"] == 1
    assert any("decode_trace.npz" in issue["detail"] for issue in result["runs"][0]["issues"])


def test_sid_hash_mismatch_fails(tmp_path):
    gen, _ = make_run(tmp_path)
    sid = Path(json.loads((gen / "test_final.json").read_text())["sid_path"])
    sid.write_bytes(sid.read_bytes() + b"x")
    result = A.audit(repo_root=tmp_path, include_passing=True)
    assert result["counts"]["FAIL"] == 1
    assert any(issue["check"] == "sid_sha256" for issue in result["runs"][0]["issues"])


def test_prediction_target_sid_mismatch_fails(tmp_path):
    gen, _ = make_run(tmp_path)
    pred = gen / "predictions/rank0.jsonl"
    rows = [json.loads(line) for line in pred.read_text().splitlines()]
    rows[1]["target_sid"] = [9, 9, 9, 9]
    pred.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    result = A.audit(repo_root=tmp_path, include_passing=True)
    assert result["counts"]["FAIL"] == 1
    assert any(issue["check"] == "prediction_sid" for issue in result["runs"][0]["issues"])


def test_trace_recall_mismatch_fails(tmp_path):
    gen, _ = make_run(tmp_path)
    path = gen / "decode_trace.npz"
    with np.load(path) as data:
        arrays = {key: data[key] for key in data.files}
    arrays["summary_json"] = np.array(json.dumps({"rows": N, "r10": 0.25, "rank_mismatches": 0}))
    np.savez_compressed(path, **arrays)
    result = A.audit(repo_root=tmp_path, include_passing=True)
    assert result["counts"]["FAIL"] == 1
    assert any(issue["check"] == "trace_recall" for issue in result["runs"][0]["issues"])


def test_stage2_target_identity_mismatch_fails(tmp_path):
    gen, _ = make_run(tmp_path)
    sid = Path(json.loads((gen / "test_final.json").read_text())["sid_path"])
    metrics = tmp_path / "results/stage2_RQ-VAE" / ARM / "stage2_metrics" / f"{sha(sid)}.json"
    payload = json.loads(metrics.read_text())
    payload["graph_target"]["sha256"] = "f" * 64
    payload["graph_target"]["rule_id"] = "issue378"
    metrics.write_text(json.dumps(payload), encoding="utf-8")
    result = A.audit(repo_root=tmp_path, include_passing=True)
    assert result["counts"]["FAIL"] == 1
    assert result["runs"][0]["archive_ready"] is False
    assert any(issue["check"] == "stage2_target_identity" for issue in result["runs"][0]["issues"])


def test_missing_stage2_target_identity_fails(tmp_path):
    gen, _ = make_run(tmp_path)
    sid = Path(json.loads((gen / "test_final.json").read_text())["sid_path"])
    metrics = tmp_path / "results/stage2_RQ-VAE" / ARM / "stage2_metrics" / f"{sha(sid)}.json"
    payload = json.loads(metrics.read_text())
    payload.pop("graph_target")
    metrics.write_text(json.dumps(payload), encoding="utf-8")
    result = A.audit(repo_root=tmp_path, include_passing=True)
    assert result["counts"]["FAIL"] == 1
    assert any(issue["check"] == "stage2_target_identity" for issue in result["runs"][0]["issues"])


def test_missing_trace_manifest_is_blocking(tmp_path):
    gen, _ = make_run(tmp_path)
    (gen / "decode_trace_manifest.json").unlink()
    result = A.audit(repo_root=tmp_path, include_passing=True)
    assert result["counts"]["FAIL"] == 1
    assert result["runs"][0]["verdict"] == "FAIL"
    assert result["runs"][0]["archive_ready"] is False
    assert any(issue["check"] == "trace_manifest" and issue["status"] == "FAIL"
               for issue in result["runs"][0]["issues"])


def test_single_gpu_accepts_1024_or_4096(tmp_path):
    make_run(tmp_path, batch_size=1024)
    result = A.audit(repo_root=tmp_path, include_passing=True)
    assert result["counts"]["PASS"] == 1

    make_run(tmp_path, batch_size=4096)
    result = A.audit(repo_root=tmp_path, include_passing=True)
    assert result["counts"]["PASS"] == 1


def test_single_gpu_rejects_other_batches(tmp_path):
    gen, _ = make_run(tmp_path, batch_size=1024)
    final_path = gen / "test_final.json"
    final = json.loads(final_path.read_text())
    final["stage3_input_config"]["batch_size"] = 2048
    final_path.write_text(json.dumps(final), encoding="utf-8")
    result = A.audit(repo_root=tmp_path, include_passing=True)
    assert result["counts"]["FAIL"] == 1
    assert any(issue["check"] == "stage3_config_batch_size" for issue in result["runs"][0]["issues"])


def test_four_rank_is_not_judged_as_single_gpu(tmp_path):
    gen, _ = make_run(tmp_path)
    final_path = gen / "test_final.json"
    final = json.loads(final_path.read_text())
    final["stage3_world_size"] = 4
    final["stage3_input_config"]["batch_size"] = 4096
    final_path.write_text(json.dumps(final), encoding="utf-8")
    result = A.audit(repo_root=tmp_path, include_passing=True)
    assert result["runs"][0]["mode"] == "four-rank"
    assert result["counts"]["FAIL"] == 1
    assert any(issue["check"] == "stage3_config_batch_size" for issue in result["runs"][0]["issues"])
