"""Issue #727 per-run Stage2 SID metrics, written before Stage3 is read."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
ARM = "TIGER_2018_graphrecip_unifiedcurv_v3_rq"
RUN_ID = sys.argv[1]
LABEL = sys.argv[2]
RUN = REPO / "results/stage2_RQ-VAE/_runs" / RUN_ID / ARM / "result"
SID = RUN / "item_sids.json"
sys.path.insert(0, str(REPO))
from tools.issue252.layer_metrics import catalogue_metrics, validation_metrics  # noqa: E402
from tools.stage4.target_identity import declared_target  # noqa: E402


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
identity = json.loads((REPO / "results/research/issue732/recip_unifiedcurv_v3_identity.json").read_text())
head = json.loads((RUN / "graphcoord_head.json").read_text())
report = {
    "schema": "genrec.sid_layers/1", "issue": 727, "label": LABEL, "arm": ARM,
    "run_id": RUN_ID, "sid": {"path": str(SID), "sha256": digest},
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
    "graph_head": head,
    "graph_target": declared_target(ARM, REPO),
    "kernel": {key: identity[key] for key in (
        "curvatures", "negative_curvatures", "positive_curvatures", "gain", "gain_baseline",
        "alpha", "sigma_negative_fine", "sigma_negative_coarse", "sigma_positive_fine", "sigma_positive_coarse", "kernel_min", "kernel_q25",
        "kernel_q50", "kernel_q75", "kernel_max", "kernel_mean", "enhanced_share",
        "damped_share", "kernel_active", "kernel_weight_all_one")},
    "read_stage3_scores": False,
    "notes": "issue732 Stage2 record before Stage3",
}
out = REPO / "results/research/issue732" / ("stage2_metrics_%s.json" % LABEL.lower())
out.write_text(json.dumps(report, indent=2) + "\n")
canonical = REPO / "results/stage2_RQ-VAE" / ARM / "stage2_metrics" / (digest + ".json")
canonical.parent.mkdir(parents=True, exist_ok=True)
canonical.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({k: report[k] for k in (
    "label", "run_id", "sid_sha256", "l1_hard_er", "l3_collision",
    "l3_refinement_gain_bits", "distinct_l2_prefixes", "distinct_trigrams",
    "entropy_bits")}, indent=1))
print(out)
