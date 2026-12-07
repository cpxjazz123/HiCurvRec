"""Issue #822 Stage2 SID metrics + kernel audit for directed graphffl K_geo v18.

Written before Stage3 scores are read (§63). Re-derives the directed FFL kernel weight
distribution from the frozen issue600 calibration and compares it with the #820 v18
identity. Reuses the issue-818 analysis path; only ARM/run/identity/kernel differ.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
ARM = "TIGER_2018_graphffl_geokernel_v18_rq"
RUN_ID = sys.argv[1] if len(sys.argv) > 1 else "stage2_c4e58baa48ca4667ad2296d2e07b5380"
RUN = REPO / "results/stage2_RQ-VAE/_runs" / RUN_ID / ARM / "result"
SID = RUN / "item_sids.json"
TREE = REPO / "stage2_RQ-VAE" / ARM
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(TREE))
from tools.issue252.layer_metrics import catalogue_metrics, validation_metrics  # noqa: E402
from tools.stage4.target_identity import declared_target  # noqa: E402

import graphcoord as GC  # noqa: E402
import graphffl as GM3  # noqa: E402
import geokernel_v18_ffl as GK  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


IDENTITY = REPO / "results/research/issue820/graphffl_geokernel_v18_identity.json"


def kernel_audit() -> dict:
    cal = GK.load_calibration()
    graph = GM3.load_forward(REPO.joinpath(*GM3.FORWARD_REL))
    _, w = GM3.ffl_adjacency(graph)
    _, _, blocks = GK._directed_edge_distances(w, cal)
    sigmas = tuple(float(np.quantile(blocks[:, k], 0.5)) for k in range(GK.CD.BLOCKS))
    weights = GK.kernel_value(blocks, sigmas, cal["curvatures"], cal["gain"])
    weights = np.asarray(weights, dtype=np.float64)
    return {
        "edges": int(weights.size),
        "directed_edges": int(w.nnz),
        "asymmetric_edges": int((w - w.T).nnz),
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
stored = json.loads(IDENTITY.read_text())
head = json.loads((RUN / "graphcoord_head.json").read_text())
audit = kernel_audit()
target = declared_target(ARM, REPO)
drift = {key: abs(audit["recomputed"][key] - float(stored[key]))
         for key in audit["recomputed"]}
items = len(rows)
occupancy = cat["codebook_occupancy"]
receipt = json.loads((RUN / "completion_receipt.json").read_text())
report = {
    "schema": "genrec.sid_layers/1", "issue": 822, "label": "graphffl_geokernel_v18_run1",
    "arm": ARM, "run_id": RUN_ID, "sid": {"path": str(SID), "sha256": digest},
    "sid_path": str(SID), "sid_sha256": digest,
    "train_input": str(train), "train_input_sha256": sha256(train),
    "items": items, "pairs": int(pq.read_metadata(train).num_rows),
    "stage2_protocol": {
        "world_size": receipt["world_size"],
        "batch_size_per_rank": receipt["batch_size_per_rank"],
        "global_batch_size": receipt["global_batch_size"],
        "last_epoch": receipt["last_epoch"],
        "exit_code": receipt["exit_code"],
        "source_digest": receipt["source_digest"],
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
        "directed": True,
        "curvatures": stored["curvatures"], "sigmas": stored["sigmas"], "gain": stored["gain"],
        "abs_weight": stored["abs_weight"], "norm_weight": stored["norm_weight"],
        "local_weight": stored["local_weight"],
        "balanced_cap": stored["balanced_cap"],
        "wedge_gain_ref": stored["wedge_gain_ref"],
        "robust_scale_quantile": stored["robust_scale_quantile"],
        "asymmetry": stored["asymmetry"],
        "negative_mass": stored["negative_mass"],
        "asymmetry_ref": stored["asymmetry_ref"],
        "curvature_gain": stored["curvature_gain"],
        "curvature_reference_norm": stored["curvature_reference_norm"],
        "amplitude_map": stored["amplitude_map"],
        "affine_intercept": stored["affine_intercept"],
        "affine_slope": stored["affine_slope"],
        "envelope_lo": stored["envelope_lo"], "envelope_hi": stored["envelope_hi"],
        "kernel_min": audit["recomputed"]["kernel_min"],
        "kernel_q25": audit["recomputed"]["kernel_q25"],
        "kernel_q50": audit["recomputed"]["kernel_q50"],
        "kernel_q75": audit["recomputed"]["kernel_q75"],
        "kernel_max": audit["recomputed"]["kernel_max"],
        "kernel_mean": audit["recomputed"]["kernel_mean"],
        "enhanced_share": audit["recomputed"]["enhanced_share"],
        "damped_share": audit["recomputed"]["damped_share"],
        "audit": {"edges": audit["edges"], "directed_edges": audit["directed_edges"],
                  "asymmetric_edges": audit["asymmetric_edges"],
                  "calibration_sha256": audit["calibration_sha256"],
                  "abs_drift_vs_issue820_identity": drift,
                  "max_abs_drift": max(drift.values())},
    },
    "stored_identity": {"path": str(IDENTITY), "sha256": sha256(IDENTITY),
                        "target_sha256": stored["target_sha256"]},
    "read_stage3_scores": False,
    "notes": "issue822 Stage2 record before Stage3; directed FFL kernel weights recomputed from the frozen issue600 calibration",
}
out = REPO / "results/research/issue822" / "stage2_metrics.json"
out.write_text(json.dumps(report, indent=2) + "\n")
canonical = REPO / "results/stage2_RQ-VAE" / ARM / "stage2_metrics" / (digest + ".json")
canonical.parent.mkdir(parents=True, exist_ok=True)
canonical.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({k: report[k] for k in (
    "run_id", "sid_sha256", "l1_hard_er", "l1_collision", "l2_collision", "l3_collision",
    "l3_refinement_gain_bits", "codebook_occupancy", "l1_positive_hit_rate",
    "l1_negative_hit_probability", "conditional_log_enrichment_bits")}, indent=1))
print(json.dumps({"kernel_max_abs_drift": max(drift.values()),
                  "kernel": {k: report["kernel"][k] for k in (
                      "kernel_min", "kernel_q25", "kernel_q50", "kernel_q75", "kernel_max",
                      "kernel_mean", "enhanced_share", "damped_share")},
                  "directed_edges": audit["directed_edges"],
                  "asymmetric_edges": audit["asymmetric_edges"]}, indent=1))
print(canonical)
