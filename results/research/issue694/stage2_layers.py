#!/usr/bin/env python3
"""Issue #694: persist the layer record for the new QuaSID Stage2 SID.

The historical analysis script was removed under CLAUDE.md §94; this is a
read-only recomputation from the exported SID and the frozen 2018 valid split.
It writes the CLAUDE.md §63 record before any Stage3 score is read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from tools.issue252.layer_metrics import catalogue_metrics, validation_metrics  # noqa: E402

ARM = "TIGER_2018_quasid2_rq"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("item_sids")
    args = ap.parse_args()
    sid = Path(args.item_sids).resolve()
    run_id = sid.parents[2].name
    payload = json.loads(sid.read_text(encoding="utf-8"))
    rows = np.asarray([[int(x) for x in value] for value in payload.values()], dtype=np.int64)
    if rows.ndim != 2 or rows.shape[1] != 4:
        raise SystemExit("expected an (items, 4) SID export")

    train = REPO / "results/stage0_build_parquet_2018/train.parquet"
    valid = REPO / "results/stage0_build_parquet_2018/valid.parquet"
    cat = catalogue_metrics(rows)
    examples = pq.read_table(valid, columns=["history", "seen_history", "target"]).to_pylist()
    val = validation_metrics(rows, examples)
    receipt_path = sid.parent / "completion_receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    checkpoint = sid.parent / "rqvae_best.pth"
    export_manifest = sid.parent / "export_manifest.json"
    config = REPO / "stage2_RQ-VAE/reproduce" / ARM / "config/train_config.json"
    source_tree = Path(receipt["source_tree"])
    output = REPO / "results/stage2_RQ-VAE" / ARM / "stage2_metrics" / (_sha(sid) + ".json")

    record = {
        "schema": "genrec.sid_layers/1",
        "arm": ARM,
        "run_id": run_id,
        "candidate_commit": "14b8b754df2e4a06310f34b7f3a167261367b016",
        "config_sha256": _sha(config),
        "source_digest_run": receipt.get("source_digest"),
        "source_tree": str(source_tree),
        "sid": {"path": str(sid), "sha256": _sha(sid)},
        "stage2_run_id": run_id,
        "sid_path": str(sid),
        "sid_sha256": _sha(sid),
        "export_manifest": str(export_manifest),
        "export_manifest_sha256": _sha(export_manifest),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha(checkpoint),
        "train_input": str(train),
        "train_input_sha256": _sha(train),
        "valid_input": str(valid),
        "valid_input_sha256": _sha(valid),
        "items": int(len(rows)),
        "pairs": int(pq.read_metadata(train).num_rows),
        "raw_width": 3,
        "final_width": 4,
        "codebook_occupancy": cat["codebook_occupancy"],
        "l1_distinct": cat["codebook_occupancy"][0],
        "distinct_l2_prefixes": cat["distinct_l2_prefixes"],
        "distinct_trigrams": cat["distinct_l3_triples"],
        "distinct_full": int(len({tuple(row) for row in rows.tolist()})),
        "l1_hard_er": val["l1_hard_er"],
        "l1_pos_prefix_hit": val["l1_positive_hit_rate"],
        "l1_neg_prefix_hit": val["l1_negative_hit_probability"],
        "l3_collision": cat["l3_collision"],
        "l4_collision": 0.0,
        "l3_refinement_gain_bits": cat["l3_refinement_gain_bits"],
        "conditional_g3_bits": val["conditional_g3"],
        "conditional_log_enrichment_bits": val["conditional_log_enrichment_bits"],
        "entropy_bits": {"l1": cat["prefix_entropy_bits"][0],
                         "l2": cat["prefix_entropy_bits"][1],
                         "l3": cat["prefix_entropy_bits"][2]},
        "validation_scope": val["scope"],
        "read_stage3_scores": False,
        "output": str(output),
    }
    text = json.dumps(record, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        if output.read_text() != text:
            raise SystemExit("refusing to overwrite a different historical record: " + str(output))
    else:
        with output.open("x") as handle:
            handle.write(text)
    print(json.dumps({k: record[k] for k in (
        "run_id", "items", "codebook_occupancy", "l3_collision", "l4_collision",
        "l3_refinement_gain_bits", "l1_hard_er", "distinct_l2_prefixes",
        "distinct_trigrams", "distinct_full", "sid_sha256")}, indent=1))
    print("record", output)
    print("sha256", _sha(output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
