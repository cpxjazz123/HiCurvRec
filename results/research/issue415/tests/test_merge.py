import json, subprocess, sys
from pathlib import Path
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[4]
SCRIPT = REPO / "results/research/issue415/merge_existing_trace.py"
PYTHON = "/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9"


def make_generation(root: Path, *, mismatch=False, duplicate=False):
    gen = root / "gen"; (gen / "predictions").mkdir(parents=True); (gen / "decode_trace_shards").mkdir()
    sid = gen / "item_sids.json"
    sid.write_text(json.dumps({str(i): [i, 0, 0, 0] for i in range(4)}))
    ckpt = gen / "HG_Rec_best.pth"; ckpt.write_bytes(b"x")
    ckpt_sha = __import__("hashlib").sha256(ckpt.read_bytes()).hexdigest()
    (gen / "HG_Rec.log").write_text("Configuration: {}\nEpoch 150/150\n")
    for rank in range(4):
        rows = np.array([rank], dtype=np.int64)
        if duplicate and rank == 1:
            rows = np.array([0, 0], dtype=np.int64)
        np.savez(gen / "decode_trace_shards" / f"rank{rank}.npz",
                 global_row=rows, target_item=rows,
                 target_sid=np.stack([rows + 1, np.ones_like(rows), np.ones_like(rows), np.ones_like(rows)], axis=1),
                 hit=np.ones(len(rows), dtype=np.int64),
                 item_rank=(np.zeros(len(rows), dtype=np.int64) if not mismatch else np.full(len(rows), 5)),
                 sid_in_final=np.ones(len(rows), dtype=bool),
                 sid_final_rank=np.zeros(len(rows), dtype=np.int64),
                 forced_hit=np.zeros(len(rows), dtype=np.int64),
                 L1_rank=np.zeros(len(rows), dtype=np.int64), L2_rank=np.zeros(len(rows), dtype=np.int64),
                 L3_rank=np.zeros(len(rows), dtype=np.int64),
                 L1_survived=np.ones(len(rows), dtype=bool), L2_survived=np.ones(len(rows), dtype=bool),
                 L3_survived=np.ones(len(rows), dtype=bool))
        with (gen / "predictions" / f"rank{rank}.jsonl").open("w") as h:
            for row in rows:
                h.write(json.dumps({"global_row": int(row), "target_item": int(row),
                                    "target_sid": [int(row) + 1, 1, 1, 1], "target_rank": 0,
                                    "hit": True, "checkpoint_sha256": ckpt_sha}) + "\n")
    (gen / "test_final.json").write_text(json.dumps({
        "n_eval": 4, "test_recall@10": 1.0, "sid_path": str(sid),
        "sid_sha256": __import__("hashlib").sha256(sid.read_bytes()).hexdigest(),
        "best_checkpoint": str(ckpt),
        "stage3_input_config": {"batch_size": 1024, "infer_size": 1, "num_epochs": 150,
                                "seed": 42, "beam_size": 20},
        "stage3_world_size": 4, "stage3_completed_epochs": 150, "stage3_run_id": str(gen),
    }))
    shards = {f"rank{i}.npz": __import__("hashlib").sha256(
        (gen / "decode_trace_shards" / f"rank{i}.npz").read_bytes()).hexdigest() for i in range(4)}
    for i in range(4):
        (gen / "decode_trace_shards" / f"rank{i}.identity.json").write_text(json.dumps({
            "schema": "genrec.decode_trace.identity/1", "rank": i, "run_id": str(gen),
            "generation": str(gen), "checkpoint_sha256": ckpt_sha,
            "sid_sha256": __import__("hashlib").sha256(sid.read_bytes()).hexdigest(),
            "world_size": 4, "batch_size_per_rank": 1024, "gradient_accumulation": 1,
            "global_batch_size": 4096, "epochs": 150, "seed": 42, "beam_size": 20,
            "shard_sha256": shards[f"rank{i}.npz"],
        }))
    (gen / "decode_trace_manifest.json").write_text(json.dumps({
        "run_id": str(gen), "generation": str(gen), "sid_sha256": __import__("hashlib").sha256(sid.read_bytes()).hexdigest(),
        "checkpoint_sha256": ckpt_sha, "world_size": 4, "batch_size_per_rank": 1024,
        "gradient_accumulation": 1, "global_batch_size": 4096, "epochs": 150,
        "seed": 42, "beam_size": 20, "shards": shards,
    }))
    return gen


def run(gen):
    return subprocess.run([PYTHON, str(SCRIPT), "TEST", "--generation", str(gen)],
                          capture_output=True, text=True)


def test_valid_merge_and_duplicate_rejection(tmp_path):
    import uuid
    base = REPO / "results/research/issue415" / ("_fixture_" + uuid.uuid4().hex)
    gen = make_generation(base)
    result = run(gen); assert result.returncode == 0, result.stderr
    receipt = json.loads((gen / "merge_receipt.json").read_text())
    assert receipt["status"] == "completed" and receipt["rows"] == 4
    dup = make_generation(REPO / "results/research/issue415" / ("_dup_" + uuid.uuid4().hex), duplicate=True)
    result = run(dup); assert result.returncode == 1
    receipt = json.loads((dup / "merge_receipt.json").read_text())
    assert receipt["status"] == "failed" and "duplicate" in receipt["error"]


def test_rank_mismatch_is_rejected(tmp_path):
    import uuid
    gen = make_generation(REPO / "results/research/issue415" / ("_bad_" + uuid.uuid4().hex), mismatch=True)
    result = run(gen); assert result.returncode == 1
    receipt = json.loads((gen / "merge_receipt.json").read_text())
    assert receipt["status"] == "failed" and "rank" in receipt["error"].lower()


def test_mixed_checkpoint_is_rejected():
    import uuid
    gen = make_generation(REPO / "results/research/issue415" / ("_mix_" + uuid.uuid4().hex))
    path = gen / "predictions" / "rank2.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["checkpoint_sha256"] = "0" * 64
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    result = run(gen); assert result.returncode == 1
    receipt = json.loads((gen / "merge_receipt.json").read_text())
    assert receipt["status"] == "failed" and "checkpoint" in receipt["error"]


def test_wrong_target_item_is_rejected():
    import uuid
    gen = make_generation(REPO / "results/research/issue415" / ("_item_" + uuid.uuid4().hex))
    path = gen / "predictions" / "rank0.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["target_item"] = 999
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    result = run(gen)
    assert result.returncode == 1
    receipt = json.loads((gen / "merge_receipt.json").read_text())
    assert receipt["status"] == "failed" and "target_sid" in receipt["error"]


def test_wrong_sid_hash_is_rejected():
    import uuid
    gen = make_generation(REPO / "results/research/issue415" / ("_sid_" + uuid.uuid4().hex))
    sid = gen / "item_sids.json"
    sid.write_bytes(sid.read_bytes() + b" ")
    result = run(gen)
    assert result.returncode == 1
    receipt = json.loads((gen / "merge_receipt.json").read_text())
    assert receipt["status"] == "failed"


@pytest.mark.parametrize("bad_token", [
    [0, 0, 0, 0],   # raw SID misused as token
    [2, 1, 1, 1],   # double +1
    [1, 1, 1, 2],   # one-position drift
])
def test_incorrect_token_namespaces_are_rejected(bad_token):
    import uuid
    gen = make_generation(REPO / "results/research/issue415" / ("_token_" + uuid.uuid4().hex))
    path = gen / "predictions" / "rank0.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["target_sid"] = bad_token
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    result = run(gen)
    assert result.returncode == 1
    receipt = json.loads((gen / "merge_receipt.json").read_text())
    assert receipt["status"] == "failed" and "target_sid" in receipt["error"]
