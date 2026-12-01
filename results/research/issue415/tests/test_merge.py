import json, subprocess, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[4]
SCRIPT = REPO / "results/research/issue415/merge_existing_trace.py"
PYTHON = "/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9"


def make_generation(root: Path, *, mismatch=False, duplicate=False):
    gen = root / "gen"; (gen / "predictions").mkdir(parents=True); (gen / "decode_trace_shards").mkdir()
    sid = gen / "item_sids.json"; sid.write_text("{}")
    ckpt = gen / "HG_Rec_best.pth"; ckpt.write_bytes(b"x")
    for rank in range(4):
        rows = np.array([rank], dtype=np.int64)
        if duplicate and rank == 1:
            rows = np.array([0, 0], dtype=np.int64)
        np.savez(gen / "decode_trace_shards" / f"rank{rank}.npz",
                 global_row=rows, target_item=rows, hit=np.ones(len(rows), dtype=np.int64),
                 item_rank=(np.zeros(len(rows), dtype=np.int64) if not mismatch else np.full(len(rows), 5)),
                 sid_in_final=np.ones(len(rows), dtype=bool),
                 sid_final_rank=np.zeros(len(rows), dtype=np.int64),
                 forced_hit=np.zeros(len(rows), dtype=np.int64),
                 L1_rank=np.zeros(len(rows), dtype=np.int64), L2_rank=np.zeros(len(rows), dtype=np.int64),
                 L3_rank=np.zeros(len(rows), dtype=np.int64),
                 L1_survived=np.ones(len(rows), dtype=bool), L2_survived=np.ones(len(rows), dtype=bool),
                 L3_survived=np.ones(len(rows), dtype=bool))
        ckpt_sha = __import__("hashlib").sha256(ckpt.read_bytes()).hexdigest()
        with (gen / "predictions" / f"rank{rank}.jsonl").open("w") as h:
            for row in rows:
                h.write(json.dumps({"global_row": int(row), "target_rank": 0,
                                    "checkpoint_sha256": ckpt_sha}) + "\n")
    (gen / "test_final.json").write_text(json.dumps({
        "n_eval": 4, "test_recall@10": 1.0, "sid_path": str(sid),
        "sid_sha256": __import__("hashlib").sha256(sid.read_bytes()).hexdigest(),
        "best_checkpoint": str(ckpt), "stage3_input_config": {"infer_size": 1},
        "stage3_run_id": str(gen),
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
