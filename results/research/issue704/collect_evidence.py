#!/usr/bin/env python3
"""Collect the Issue #704 Stage2/Stage3 full-run evidence after the run."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
STAGE2_RUN = "stage2_5bc6c48c13b34065a084baf417ebde28"
STAGE2_RESULT = (REPO / "results/stage2_RQ-VAE/_runs" / STAGE2_RUN
                 / "TIGER_2018_guided_rq/result")
STAGE2_SRC = (REPO / "results/stage2_RQ-VAE/_runs" / STAGE2_RUN
              / "TIGER_2018_guided_rq/src")
CANDIDATE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_guided_rq"
SNAPSHOT = REPO / "results/research/issue695/snapshot/stage3_T5Train"
STAGE3_VARIANT = "TIGER_2018_guided_rq"
STAGE3_ROOT = REPO / "results/stage3_T5Train" / STAGE3_VARIANT


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest_tree(tree: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(p for p in tree.rglob("*.py")
                   if "__pycache__" not in p.parts and "tests" not in p.parts)
    config = tree / "config/train_config.json"
    if config.is_file():
        files.append(config)
    for path in files:
        digest.update(str(path.relative_to(tree)).encode())
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha(path)))
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generation", required=True)
    args = parser.parse_args()
    generation = STAGE3_ROOT / "logs/Amazon_2018_Instruments" / args.generation
    test_final = generation / "test_final.json"
    if not test_final.is_file():
        raise SystemExit(f"no test_final.json at {test_final}")
    sid = STAGE2_RESULT / "item_sids.json"
    payload = json.loads(sid.read_text())
    rows = [tuple(int(x) for x in v) for v in payload.values()]
    triples = {row[:3] for row in rows}
    import numpy as np
    bucket_table = np.load(REPO / "results/research/issue354/guided_sid_buckets.npz",
                           allow_pickle=True)["buckets"].astype("int64")
    first = np.array([row[0] for row in rows], dtype="int64")
    test = json.loads(test_final.read_text())
    config = test.get("stage3_input_config", {})
    ckpt = Path(test["best_checkpoint"])
    ref_ckpt = STAGE2_RESULT / "rqvae_best.pth"
    stage2_manifest = json.loads((STAGE2_RESULT / "export_manifest.json").read_text())
    source_diff = subprocess.run(
        ["diff", "-qr", "--exclude=__pycache__", "--exclude=execution_entry.py",
         "--exclude=tests", "--exclude=.pytest_cache", "--exclude=logs",
         "--exclude=dataset", str(STAGE2_SRC), str(CANDIDATE)],
        capture_output=True, text=True)
    evidence = {
        "schema": "genrec.issue704.full_run/1",
        "stage2": {
            "run_id": STAGE2_RUN,
            "candidate_commit": "bba98ac72c778ee521ca41fbd11ecef90e5cc0e3",
            "candidate_tree_digest": digest_tree(CANDIDATE),
            "source_snapshot_digest": digest_tree(STAGE2_SRC),
            "source_snapshot_matches_candidate": source_diff.returncode == 0,
            "source_diff": (source_diff.stdout + source_diff.stderr).strip()[:2000],
            "config_sha256": sha(STAGE2_SRC / "config/train_config.json"),
            "item_sids": str(sid),
            "item_sids_sha256": sha(sid),
            "checkpoint": str(ref_ckpt),
            "checkpoint_sha256": sha(ref_ckpt),
            "export_manifest_sha256": sha(STAGE2_RESULT / "export_manifest.json"),
            "export_manifest": stage2_manifest,
            "items": len(rows),
            "row_widths": sorted({len(row) for row in rows}),
            "first_codes_match_attribute_table": bool((first == bucket_table).all()),
            "distinct_triples": len(triples),
            "collision": 1.0 - len(triples) / len(rows),
            "unique_full_sid": len(set(rows)),
            "level_unique": [len({row[i] for row in rows}) for i in range(4)],
            "raw_collision_train_end": 0.1730497883491232,
            "gate_omitted_forced_first_codes": True,
            "gate_no_forced_sha256": sha(STAGE2_RESULT / "item_sids.gate_no_forced.json"),
            "trainer_sha256": sha(STAGE2_RESULT / "item_sids.trainer.json"),
        },
        "stage3": {
            "generation": args.generation,
            "snapshot_commit": "9956a50d6d8dc8f9af4ec979250c6e892f02f33e",
            "trainer_sha256": sha(SNAPSHOT / "train_HG-Rec.py"),
            "beam_sha256": sha(SNAPSHOT / "sid_beam_search.py"),
            "test_final": str(test_final),
            "test_final_sha256": sha(test_final),
            "checkpoint": str(ckpt),
            "checkpoint_sha256": sha(ckpt),
            "hg_rec_log_sha256": sha(generation / "HG_Rec.log"),
            "training_metrics_sha256": sha(generation / "training_metrics.jsonl"),
            "predictions_sha256": sha(generation / "predictions/rank0.jsonl")
            if (generation / "predictions/rank0.jsonl").is_file() else None,
            "protocol": {
                "world_size": test.get("stage3_world_size"),
                "batch_size": config.get("batch_size"),
                "infer_size": config.get("infer_size"),
                "num_epochs": config.get("num_epochs"),
                "seed": config.get("seed"),
                "beam_size": config.get("beam_size"),
                "no_eval": config.get("no_eval"),
                "skip_test": config.get("skip_test"),
            },
            "sid_sha256": test.get("sid_sha256"),
            "stage2_checkpoint_sha256": test.get("stage2_checkpoint_sha256"),
            "metrics": {k: test[k] for k in ("n_eval", "test_recall@5", "test_recall@10",
                                             "test_ndcg@5", "test_ndcg@10")},
        },
    }
    out = REPO / "results/research/issue704/evidence.json"
    out.write_text(json.dumps(evidence, indent=2))
    print(json.dumps(evidence, indent=2))
    checks = [
        evidence["stage2"]["first_codes_match_attribute_table"],
        evidence["stage2"]["unique_full_sid"] == 9922,
        evidence["stage2"]["source_snapshot_matches_candidate"],
        evidence["stage3"]["sid_sha256"] == evidence["stage2"]["item_sids_sha256"],
        evidence["stage3"]["stage2_checkpoint_sha256"] == evidence["stage2"]["checkpoint_sha256"],
        evidence["stage3"]["trainer_sha256"] == "a0780aa6892b694538de2265172e0691fe48cb425c2f2757d4d21c1b1f9ecd96",
        evidence["stage3"]["beam_sha256"] == "22632b0cf42d4cd4c43ca089ab4b5a77e5472aaf00c308d4e87c8449106a8df6",
        evidence["stage3"]["protocol"]["world_size"] == 1,
        evidence["stage3"]["protocol"]["batch_size"] == 4096,
        evidence["stage3"]["protocol"]["infer_size"] == 512,
        evidence["stage3"]["protocol"]["num_epochs"] == 150,
        evidence["stage3"]["protocol"]["seed"] == 42,
        evidence["stage3"]["protocol"]["beam_size"] == 20,
    ]
    print("checks", checks)
    return 0 if all(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
