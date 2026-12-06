"""Issue #774 Stage2 SID metrics + kernel distribution audit for the locked directed graphffl arm.

Written before Stage3 scores are read. Adapts the issue #772 record script to the
graphffl identity (directed flag, asymmetric edges, q25/q75 kernel quantiles) and
re-derives the kernel weight distribution from the frozen calibration instead of
trusting the stored numbers.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
ARM = "TIGER_2018_graphffl_geokernel_rq"
RUN_ID = "stage2_3e15705f89f74534b43ca5f4e30f0794"
RUN = REPO / "results/stage2_RQ-VAE/_runs" / RUN_ID / ARM / "result"
SID = RUN / "item_sids.json"
TREE = REPO / "stage2_RQ-VAE" / ARM
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(TREE))
from tools.issue252.layer_metrics import catalogue_metrics, validation_metrics  # noqa: E402
from tools.stage4.target_identity import declared_target  # noqa: E402

import graphcoord as GC  # noqa: E402
import graphffl as GF  # noqa: E402
import geokernel_ffl as GK  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def kernel_audit() -> dict:
    """Re-derive the actual K_geo weights from the frozen calibration."""
    cal = GK.load_calibration()
    graph = GF.load_forward(REPO.joinpath(*GF.FORWARD_REL))
    _, weights, sigmas = GK.directed_kernel_adjacency(graph, cal)
    weights = np.asarray(weights, dtype=np.float64)
    w = np.abs(np.asarray(cal["curvatures"], dtype=np.float64))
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
        "weights_c_over_abs_sum": (w / w.sum()).tolist(),
        "sigmas": list(sigmas),
        "calibration_sha256": cal["sha256"],
        "gain": float(cal["gain"]),
    }


payload = json.loads(SID.read_text(encoding="utf-8"))
rows = np.asarray([payload[str(i)] for i in range(len(payload))], dtype=np.int64)
train = REPO / "results/stage0_build_parquet_2018/train.parquet"
valid = REPO / "results/stage0_build_parquet_2018/valid.parquet"
examples = pq.read_table(valid, columns=["history", "seen_history", "target"]).to_pylist()
cat = catalogue_metrics(rows)
val = validation_metrics(rows, examples)
digest = sha256(SID)
identity = json.loads((REPO / "results/research/issue773/graphffl_geokernel_identity.json").read_text())
head = json.loads((RUN / "graphcoord_head.json").read_text())
audit = kernel_audit()
target = declared_target(ARM, REPO)
stored = identity
drift = {key: abs(audit["recomputed"][key] - float(stored[key]))
         for key in audit["recomputed"]}
items = len(rows)
occupancy = cat["codebook_occupancy"]
report = {
    "schema": "genrec.sid_layers/1", "issue": 774, "label": "graphffl_geokernel_r1", "arm": ARM,
    "run_id": RUN_ID, "sid": {"path": str(SID), "sha256": digest},
    "sid_path": str(SID), "sid_sha256": digest,
    "train_input": str(train), "train_input_sha256": sha256(train),
    "items": items, "pairs": int(pq.read_metadata(train).num_rows),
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
                        "excluded_empty_negative_population": val["excluded_empty_negative_population"]},
    "l1_collision": 1.0 - cat["codebook_occupancy"][0] / items,
    "l2_collision": 1.0 - cat["distinct_l2_prefixes"] / items,
    "l3_collision": cat["l3_collision"],
    "l3_refinement_gain_bits": cat["l3_refinement_gain_bits"],
    "l1_distinct": occupancy[0], "distinct_l2_prefixes": cat["distinct_l2_prefixes"],
    "distinct_trigrams": cat["distinct_l3_triples"], "distinct_full": int(len(np.unique(rows, axis=0))),
    "codebook_occupancy": occupancy,
    "entropy_bits": {"L1": cat["prefix_entropy_bits"][0],
                     "L2": cat["prefix_entropy_bits"][1],
                     "L3": cat["prefix_entropy_bits"][2]},
    "graph_head": head,
    "graph_target": target,
    "kernel": {
        "directed": stored["directed"], "asymmetric_edges": stored["asymmetric_edges"],
        "curvatures": stored["curvatures"], "sigmas": stored["sigmas"], "gain": stored["gain"],
        "norm_weight": stored["norm_weight"],
        "kernel_min": audit["recomputed"]["kernel_min"],
        "kernel_q25": audit["recomputed"]["kernel_q25"],
        "kernel_q50": audit["recomputed"]["kernel_q50"],
        "kernel_q75": audit["recomputed"]["kernel_q75"],
        "kernel_max": audit["recomputed"]["kernel_max"],
        "kernel_mean": audit["recomputed"]["kernel_mean"],
        "enhanced_share": audit["recomputed"]["enhanced_share"],
        "damped_share": audit["recomputed"]["damped_share"],
        "audit": {"edges": audit["edges"], "calibration_sha256": audit["calibration_sha256"],
                  "weights_c_over_abs_sum": audit["weights_c_over_abs_sum"],
                  "abs_drift_vs_issue773_identity": drift,
                  "max_abs_drift": max(drift.values())},
    },
    "stored_identity": {"path": str(REPO / "results/research/issue773/graphffl_geokernel_identity.json"),
                        "sha256": sha256(REPO / "results/research/issue773/graphffl_geokernel_identity.json"),
                        "target_sha256": stored["target_sha256"]},
    "read_stage3_scores": False,
    "notes": "issue774 Stage2 record before Stage3; kernel weights recomputed from the frozen calibration",
}
out = REPO / "results/research/issue774" / "stage2_metrics.json"
out.write_text(json.dumps(report, indent=2) + "\n")
canonical = REPO / "results/stage2_RQ-VAE" / ARM / "stage2_metrics" / (digest + ".json")
canonical.parent.mkdir(parents=True, exist_ok=True)
canonical.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({k: report[k] for k in (
    "run_id", "sid_sha256", "l1_hard_er", "l1_collision", "l2_collision", "l3_collision",
    "l3_refinement_gain_bits", "codebook_occupancy", "l1_positive_hit_rate",
    "l1_negative_hit_probability", "conditional_log_enrichment_bits")}, indent=1))
print(json.dumps({"kernel_max_abs_drift": max(drift.values()), "kernel": report["kernel"]["recomputed"] if False else {
    k: report["kernel"][k] for k in ("kernel_min", "kernel_q25", "kernel_q50", "kernel_q75",
                                     "kernel_max", "kernel_mean", "enhanced_share", "damped_share")}}, indent=1))
print(canonical)
