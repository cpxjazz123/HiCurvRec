"""Issue #1038: pre-Stage3 SID layer record (CLAUDE.md §63), manual recompute.

Usage: stage2_metrics.py <motif> <arm> <run_id>
"""
from __future__ import annotations
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
motif, arm, run_id = sys.argv[1:4]
RUN = REPO / "results/stage2_RQ-VAE/_runs" / run_id / arm / "result"
SID = RUN / "item_sids.json"
sys.path.insert(0, str(REPO))
from tools.issue252.layer_metrics import catalogue_metrics, validation_metrics


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


payload = json.loads(SID.read_text(encoding="utf-8"))
rows = np.asarray([payload[str(i)] for i in range(len(payload))], dtype=np.int64)
train = REPO / "results/stage0_build_parquet_2018/train.parquet"
valid = REPO / "results/stage0_build_parquet_2018/valid.parquet"
examples = pq.read_table(valid, columns=["history", "seen_history", "target"]).to_pylist()
cat = catalogue_metrics(rows)
val = validation_metrics(rows, examples)
digest = sha256(SID)
out = REPO / "results/stage2_RQ-VAE" / arm / "stage2_metrics" / (digest + ".json")
meta = json.loads((RUN / "graphcoord_head.json").read_text())
identity = json.loads((REPO / "results/research/issue1036" / f"{motif}_u1b_identity.json").read_text())
report = {
    "schema": "genrec.sid_layers/1", "arm": arm, "run_id": run_id,
    "sid": {"path": str(SID), "sha256": digest}, "stage2_run_id": run_id,
    "sid_path": str(SID), "sid_sha256": digest,
    "train_input": str(train), "train_input_sha256": sha256(train),
    "items": len(rows), "pairs": int(pq.read_metadata(train).num_rows),
    "l1_hard_er": val["l1_hard_er"],
    "l1_pos_prefix_hit": val["l1_positive_hit_rate"],
    "l1_neg_prefix_hit": val["l1_negative_hit_probability"],
    "l1_distinct": cat["codebook_occupancy"][0],
    "distinct_l2_prefixes": cat["distinct_l2_prefixes"],
    "distinct_trigrams": cat["distinct_l3_triples"],
    "distinct_full": int(len(np.unique(rows, axis=0))),
    "l3_collision": cat["l3_collision"], "l4_collision": 0.0,
    "l3_refinement_gain_bits": cat["l3_refinement_gain_bits"],
    "conditional_g3_bits": None,
    "entropy_bits": {"L1": cat["prefix_entropy_bits"][0],
                     "L2": cat["prefix_entropy_bits"][1],
                     "L3": cat["prefix_entropy_bits"][2]},
    "codebook_occupancy": cat["codebook_occupancy"],
    "graph_target": identity, "graph_head": meta,
    "read_stage3_scores": False, "notes": "issue1038 manual record before Stage3",
}
out.parent.mkdir(parents=True, exist_ok=True)
if out.exists() and out.read_text() != json.dumps(report, indent=2) + "\n":
    raise SystemExit("refuse overwrite")
out.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({k: report[k] for k in (
    "l1_hard_er", "l1_pos_prefix_hit", "l1_neg_prefix_hit", "l3_collision",
    "l3_refinement_gain_bits", "entropy_bits", "distinct_l2_prefixes",
    "distinct_trigrams", "sid_sha256")}, indent=1))
print(out)
