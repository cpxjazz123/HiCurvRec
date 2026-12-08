"""Issue #909: Stage2 SID metrics + kernel audit for K_geo v28 graphm4.

Written before any Stage3 score is read (CLAUDE.md §63).  Recomputes the v28 m4
kernel weights from the frozen #572 wedge calibration and records the SID
layers, validation P/N, l1_hard_er and protocol receipt.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
ARM = "TIGER_2018_graphm4_geokernel_v28_rq"
RUN_ID = "stage2_2d94de6cc26d44deb398636b1a242a05"
RUN = REPO / "results/stage2_RQ-VAE/_runs" / RUN_ID / ARM / "result"
SID = RUN / "item_sids.json"
TREE = REPO / "stage2_RQ-VAE" / ARM
IDENTITY = TREE / "target_identity.json"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(TREE))
from tools.issue252.layer_metrics import catalogue_metrics, validation_metrics  # noqa: E402

import graphcoord as GC  # noqa: E402
import graphm4 as GM4  # noqa: E402
import geokernel_v28_m4 as GK  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def kernel_audit() -> dict:
    cal = GK.load_calibration()
    graph = GC.load_adjacency(REPO.joinpath(*GC.GRAPH_REL))
    a = GM4.square_motif_adjacency(graph)
    _, _, blocks = GK._edge_block_distances(a, cal)
    sigmas = tuple(float(np.quantile(blocks[:, k], 0.5)) for k in range(GK.BLOCKS))
    weights = np.asarray(GK.kernel_value(blocks, sigmas, cal["curvatures"], cal["gain"]))
    return {
        "edges": int(weights.size),
        "recomputed": {
            "kernel_min": float(weights.min()),
            "kernel_q25": float(np.quantile(weights, 0.25)),
            "kernel_q50": float(np.quantile(weights, 0.50)),
            "kernel_q75": float(np.quantile(weights, 0.75)),
            "kernel_max": float(weights.max()),
            "kernel_mean": float(weights.mean()),
            "enhanced_share": float((weights > 1).mean()),
            "damped_share": float((weights < 1).mean()),
        },
        "sigmas": list(sigmas),
        "calibration_sha256": cal["sha256"],
        "gain": float(cal["gain"]),
    }


if not SID.is_file():
    raise SystemExit(f"missing {SID}")

payload = json.loads(SID.read_text(encoding="utf-8"))
rows = np.asarray([payload[str(i)] for i in range(len(payload))], dtype=np.int64)
train = REPO / "results/stage0_build_parquet_2018/train.parquet"
valid = REPO / "results/stage0_build_parquet_2018/valid.parquet"
examples = pq.read_table(valid, columns=["history", "seen_history", "target"]).to_pylist()
cat = catalogue_metrics(rows)
val = validation_metrics(rows, examples)
digest = sha256(SID)
stored = json.loads(IDENTITY.read_text())
head = json.loads((RUN / "graphcoord_head.json").read_text())
audit = kernel_audit()
drift = {key: abs(audit["recomputed"][key] - float(stored[key]))
         for key in audit["recomputed"] if key in stored}
items = len(rows)
occupancy = cat["codebook_occupancy"]
receipt = json.loads((RUN / "completion_receipt.json").read_text())
report = {
    "schema": "genrec.sid_layers/1",
    "issue": 909,
    "label": "graphm4_geokernel_v28_run1",
    "arm": ARM,
    "run_id": RUN_ID,
    "sid": {"path": str(SID), "sha256": digest},
    "sid_path": str(SID),
    "sid_sha256": digest,
    "train_input": str(train),
    "train_input_sha256": sha256(train),
    "items": items,
    "pairs": int(pq.read_metadata(train).num_rows),
    "stage2_protocol": {
        "world_size": receipt.get("world_size"),
        "batch_size_per_rank": receipt.get("batch_size_per_rank"),
        "global_batch_size": receipt.get("global_batch_size"),
        "last_epoch": receipt.get("last_epoch"),
        "exit_code": receipt.get("exit_code"),
        "source_digest": receipt.get("source_digest"),
    },
    "l1_hard_er": val["l1_hard_er"],
    "l1_positive_hit_rate": val["l1_positive_hit_rate"],
    "l1_negative_hit_probability": val["l1_negative_hit_probability"],
    "positive_hit_rates_by_level": val["positive_hit_rates_by_level"],
    "negative_hit_probabilities_by_level": val["negative_hit_probabilities_by_level"],
    "positive_hits_by_level": val["positive_hits_by_level"],
    "expected_negative_mass_by_level": val["expected_negative_mass_by_level"],
    "conditional_g3": val["conditional_g3"],
    "conditional_log_enrichment_bits": val["conditional_log_enrichment_bits"],
    "conditional_prefix_survival_difference": val["conditional_prefix_survival_difference"],
    "validation_rows": {"rows": val["rows"], "effective_rows": val["effective_rows"],
                        "excluded_empty_history": val["excluded_empty_history"],
                        "excluded_empty_negative_population": val[
                            "excluded_empty_negative_population"]},
    "l1_collision": 1.0 - cat["codebook_occupancy"][0] / items,
    "l2_collision": 1.0 - cat["distinct_l2_prefixes"] / items,
    "l3_collision": cat["l3_collision"],
    "l3_refinement_gain_bits": cat["l3_refinement_gain_bits"],
    "l1_distinct": occupancy[0],
    "distinct_l2_prefixes": cat["distinct_l2_prefixes"],
    "distinct_trigrams": cat["distinct_l3_triples"],
    "distinct_full": int(len(np.unique(rows, axis=0))),
    "codebook_occupancy": occupancy,
    "entropy_bits": {"L1": cat["prefix_entropy_bits"][0],
                     "L2": cat["prefix_entropy_bits"][1],
                     "L3": cat["prefix_entropy_bits"][2]},
    "graph_head": head,
    "graph_target": {
        "path": stored["path"],
        "sha256": stored["sha256"],
        "content_digest": stored["content_digest"],
        "rule_id": stored["rule_id"],
    },
    "kernel": {
        "directed": False,
        "curvatures": stored["curvatures"],
        "weights": stored["weights"],
        "abs_weights": stored["abs_weights"],
        "sigmas": stored["sigmas"],
        "gain": stored["gain"],
        "negative_mass": stored["negative_mass"],
        "anisotropy": stored["anisotropy"],
        "blend": stored["blend"],
        "cap_pos": stored["cap_pos"],
        "cap_neg": stored["cap_neg"],
        "median_neutral": stored["median_neutral"],
        "amplitude_map": "nonnegative_magnitude_high_dynamic_range_v28",
        **audit["recomputed"],
        "audit": {"edges": audit["edges"], "calibration_sha256": audit["calibration_sha256"],
                  "abs_drift_vs_identity": drift, "max_abs_drift": max(drift.values())},
    },
    "stored_identity": {"path": str(IDENTITY), "sha256": sha256(IDENTITY),
                        "target_sha256": stored["sha256"]},
    "checkpoint": {"path": str(RUN / "rqvae_best.pth"),
                   "sha256": sha256(RUN / "rqvae_best.pth")},
    "read_stage3_scores": False,
    "notes": "issue909 Stage2 record before Stage3; v28 m4 kernel weights recomputed from the frozen #572 wedge calibration",
}
out = REPO / "results/research/issue909" / "STAGE2_METRICS.json"
out.write_text(json.dumps(report, indent=2) + "\n")
canonical = REPO / "results/stage2_RQ-VAE" / ARM / "stage2_metrics" / (digest + ".json")
canonical.parent.mkdir(parents=True, exist_ok=True)
canonical.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({k: report[k] for k in (
    "run_id", "sid_sha256", "l1_hard_er", "l1_collision", "l2_collision", "l3_collision",
    "l3_refinement_gain_bits", "codebook_occupancy", "l1_positive_hit_rate",
    "l1_negative_hit_probability", "conditional_log_enrichment_bits")}, indent=1))
print(json.dumps({"kernel": {k: report["kernel"][k] for k in (
    "kernel_min", "kernel_q25", "kernel_q50", "kernel_q75", "kernel_max", "kernel_mean",
    "enhanced_share", "damped_share")}, "max_abs_drift": report["kernel"]["audit"]["max_abs_drift"]},
    indent=1))
print(canonical)
