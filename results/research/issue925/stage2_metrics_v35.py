"""Issue #922: Stage2 SID metrics + v35 kernel audit, written before Stage3 scores."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
ARM = "TIGER_2018_graphwedge_geokernel_v35_rq"
TREE = REPO / "stage2_RQ-VAE" / ARM
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(TREE))
from tools.issue252.layer_metrics import catalogue_metrics, validation_metrics  # noqa: E402

import graphwedge as GW  # noqa: E402
import geokernel_v35_wedge as GK  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def kernel_audit() -> dict:
    cal = GK.load_calibration()
    graph = GW.load_undirected(REPO.joinpath(*GW.GRAPH_REL))
    a = GW.motif_matrix(graph)[0]
    _, _, blocks = GK._edge_block_distances(a, cal)
    sigmas = np.asarray(cal["block_scales"], dtype=np.float64)
    sp, sn, rp, rn = GK.group_scores(blocks, sigmas, cal["curvatures"])
    score = GK.signed_balanced_score(blocks, sigmas, cal["curvatures"])
    weights = np.asarray(GK.kernel_value(blocks, sigmas, cal["curvatures"], GK.G_PRIOR))
    return {
        "edges": int(weights.size),
        "recomputed": {
            "kernel_min": float(weights.min()),
            "kernel_q25": float(np.quantile(weights, 0.25)),
            "kernel_q50": float(np.quantile(weights, 0.50)),
            "kernel_q75": float(np.quantile(weights, 0.75)),
            "kernel_max": float(weights.max()),
            "kernel_mean": float(weights.mean()),
            "dynamic_range": float(weights.max() / weights.min()),
            "enhanced_share": float((weights > 1).mean()),
            "damped_share": float((weights < 1).mean()),
        },
        "rms_score_positive": float(rp),
        "rms_score_negative": float(rn),
        "score_min": float(score.min()),
        "score_q50": float(np.quantile(score, 0.50)),
        "score_max": float(score.max()),
        "score_negative_share": float((score < 0).mean()),
        "sigmas": list(sigmas),
        "calibration_sha256": cal["sha256"],
        "g_prior": GK.G_PRIOR,
    }


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: stage2_metrics_v35.py <item_sids.json>")
    sid = Path(sys.argv[1]).resolve()
    run = sid.parent
    payload = json.loads(sid.read_text(encoding="utf-8"))
    rows = np.asarray([payload[str(i)] for i in range(len(payload))], dtype=np.int64)
    valid = REPO / "results/stage0_build_parquet_2018/valid.parquet"
    train = REPO / "results/stage0_build_parquet_2018/train.parquet"
    examples = pq.read_table(valid, columns=["history", "seen_history", "target"]).to_pylist()
    cat = catalogue_metrics(rows)
    val = validation_metrics(rows, examples)
    digest = sha256(sid)
    stored = json.loads((REPO / "results/research/issue924/graphwedge_geokernel_v35_identity.json").read_text())
    audit = kernel_audit()
    items = len(rows)
    occupancy = cat["codebook_occupancy"]
    receipt_path = run / "completion_receipt.json"
    receipt = json.loads(receipt_path.read_text()) if receipt_path.is_file() else {}
    workspace_path = run.parent / "workspace.json"
    workspace = json.loads(workspace_path.read_text()) if workspace_path.is_file() else {}
    run_id = workspace.get("run_id", run.parent.name)
    head_path = run / "graphcoord_head.json"
    head = json.loads(head_path.read_text()) if head_path.is_file() else {}
    report = {
        "schema": "genrec.sid_layers/1",
        "issue": 922,
        "label": "graphwedge_geokernel_v35_run1",
        "arm": ARM,
        "run_id": run_id,
        "run_dir": str(run),
        "sid": {"path": str(sid), "sha256": digest},
        "sid_path": str(sid),
        "sid_sha256": digest,
        "train_input": str(train),
        "train_input_sha256": sha256(train),
        "items": items,
        "pairs": int(pq.read_metadata(train).num_rows),
        "stage2_protocol": {
            "world_size": receipt.get("world_size"),
            "batch_size_per_rank": receipt.get("batch_size_per_rank"),
            "gradient_accumulation_steps": receipt.get("gradient_accumulation_steps"),
            "global_batch_size": receipt.get("global_batch_size"),
            "last_epoch": receipt.get("last_epoch"),
            "exit_code": receipt.get("exit_code"),
            "source_digest": receipt.get("source_digest"),
            "single_card": receipt.get("single_card"),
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
        "l1_collision": 1.0 - occupancy[0] / items,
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
            "path": stored["target_path"],
            "sha256": stored["target_sha256"],
            "content_digest": stored["target_digest"],
            "rule_id": stored["rule_id"],
            "g_prior": stored["g_prior"],
            "rms_score_positive": stored["rms_score_positive"],
            "rms_score_negative": stored["rms_score_negative"],
        },
        "kernel": {
            "directed": False,
            "curvatures": stored["curvatures"],
            "weights_positive": stored["weights_positive"],
            "weights_negative": stored["weights_negative"],
            "sigmas": stored["sigmas"],
            "g_prior": stored["g_prior"],
            "score_rule": stored["score_rule"],
            "kernel_rule": stored["kernel_rule"],
            **audit["recomputed"],
            "audit": {"edges": audit["edges"], "calibration_sha256": audit["calibration_sha256"],
                      "rms_score_positive": audit["rms_score_positive"],
                      "rms_score_negative": audit["rms_score_negative"],
                      "score_negative_share": audit["score_negative_share"],
                      "score_min": audit["score_min"], "score_q50": audit["score_q50"],
                      "score_max": audit["score_max"],
                      "abs_drift_vs_identity": {
                          key: abs(audit["recomputed"][key] - float(stored[key]))
                          for key in audit["recomputed"] if key in stored}},
        },
        "stored_identity": {"path": str(REPO / "results/research/issue924/graphwedge_geokernel_v35_identity.json"),
                            "sha256": sha256(REPO / "results/research/issue924/graphwedge_geokernel_v35_identity.json"),
                            "target_sha256": stored["target_sha256"]},
        "checkpoint": ({"path": str(run / "rqvae_best.pth"),
                        "sha256": sha256(run / "rqvae_best.pth")}
                       if (run / "rqvae_best.pth").is_file() else None),
        "read_stage3_scores": False,
        "notes": "issue925 Stage2 record before Stage3; v35 kernel recomputed from the frozen #572 wedge calibration",
    }
    out = REPO / "results/research/issue925" / "STAGE2_METRICS.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    canonical = REPO / "results/stage2_RQ-VAE" / ARM / "stage2_metrics" / (digest + ".json")
    canonical.parent.mkdir(parents=True, exist_ok=True)
    canonical.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in (
        "sid_sha256", "l1_hard_er", "l1_collision", "l2_collision", "l3_collision",
        "l3_refinement_gain_bits", "codebook_occupancy", "entropy_bits",
        "l1_positive_hit_rate", "l1_negative_hit_probability",
        "conditional_log_enrichment_bits")}, indent=1))
    print(json.dumps({"kernel": {k: report["kernel"][k] for k in (
        "kernel_min", "kernel_q25", "kernel_q50", "kernel_q75", "kernel_max", "kernel_mean",
        "dynamic_range", "enhanced_share", "damped_share")}}, indent=1))
    print(canonical)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
