"""Issue #928: graphm4 v28 Stage2 SID metrics + kernel audit (before Stage3)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse

REPO = Path(__file__).resolve().parents[3]
ARM = "TIGER_2018_graphm4_geokernel_v29_rq"
TREE = REPO / "stage2_RQ-VAE" / ARM
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(TREE))
from tools.issue252.layer_metrics import catalogue_metrics, validation_metrics  # noqa: E402

import graphcoord as GC  # noqa: E402
import graphm4 as GM  # noqa: E402
import geokernel_v29_m4 as GK  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_graph():
    path = REPO / "assets" / "behavior_graph_2018" / "undirected.npz"
    GC.verify_input(path, GC.GRAPH_SHA256, "undirected graph")
    with np.load(path, allow_pickle=False) as data:
        values = np.asarray(data["data"], dtype=np.float64)
        indices = np.asarray(data["indices"], dtype=np.int64)
        indptr = np.asarray(data["indptr"], dtype=np.int64)
        shape = tuple(int(v) for v in data["shape"])
    rows = np.repeat(np.arange(shape[0], dtype=np.int64), np.diff(indptr))
    g = sparse.csr_matrix((values, (rows, indices)), shape=shape)
    g.sum_duplicates(); g.sort_indices()
    return g


def kernel_audit() -> dict:
    cal = GK.load_calibration()
    graph = load_graph()
    a = GM.square_motif_adjacency(graph)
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
            "dynamic_range": float(weights.max() / weights.min()),
            "enhanced_share": float((weights > 1).mean()),
            "damped_share": float((weights < 1).mean()),
        },
        "sigmas": list(sigmas),
        "cap_pos": float(GK.caps(cal["curvatures"], cal["gain"])[0]),
        "cap_neg": float(GK.caps(cal["curvatures"], cal["gain"])[1]),
        "calibration_sha256": cal["sha256"],
        "gain": float(cal["gain"]),
        "curvatures": cal["curvatures"].tolist(),
    }


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: stage2_metrics_v28_m4.py <item_sids.json>")
    sid = Path(sys.argv[1]).resolve()
    run = sid.parent
    payload = json.loads(sid.read_text(encoding="utf-8"))
    rows = np.asarray([payload[str(i)] for i in range(len(payload))], dtype=np.int64)
    train = REPO / "results/stage0_build_parquet_2018/train.parquet"
    valid = REPO / "results/stage0_build_parquet_2018/valid.parquet"
    examples = pq.read_table(valid, columns=["history", "seen_history", "target"]).to_pylist()
    cat = catalogue_metrics(rows)
    val = validation_metrics(rows, examples)
    digest = sha256(sid)
    sidecar = json.loads((TREE / "target_identity.json").read_text())
    audit = kernel_audit()
    occupancy = cat["codebook_occupancy"]
    items = len(rows)
    receipt_path = run / "completion_receipt.json"
    receipt = json.loads(receipt_path.read_text()) if receipt_path.is_file() else {}
    head_path = run / "graphcoord_head.json"
    head = json.loads(head_path.read_text()) if head_path.is_file() else {}
    report = {
        "schema": "genrec.sid_layers/1",
        "issue": 928,
        "label": "graphm4_geokernel_v29_run_global4096",
        "arm": ARM,
        "run_id": run.parents[1].name,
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
        "l1_unique": int(occupancy[0]),
        "distinct_l2_prefixes": cat["distinct_l2_prefixes"],
        "distinct_trigrams": cat["distinct_l3_triples"],
        "distinct_full": int(len(np.unique(rows, axis=0))),
        "codebook_occupancy": occupancy,
        "entropy_bits": {"L1": cat["prefix_entropy_bits"][0],
                         "L2": cat["prefix_entropy_bits"][1],
                         "L3": cat["prefix_entropy_bits"][2]},
        "graph_head": head,
        "graph_target": {
            "path": sidecar["path"],
            "sha256": sidecar["sha256"],
            "content_digest": sidecar["content_digest"],
            "rule_id": sidecar["rule_id"],
            "curvatures": sidecar["curvatures"],
            "weights": sidecar["weights"],
            "negative_mass": sidecar.get("negative_mass"),
            "gain": sidecar.get("gain"),
        },
        "kernel": {
            "directed": False,
            "curvatures": sidecar["curvatures"],
            "weights": sidecar["weights"],
            "sigmas": audit["sigmas"],
            "gain": audit["gain"],
            "cap_pos": audit["cap_pos"],
            "cap_neg": audit["cap_neg"],
            "negative_mass": 0.0,
            **audit["recomputed"],
            "audit": {"edges": audit["edges"], "calibration_sha256": audit["calibration_sha256"],
                      "abs_drift_vs_identity": {
                          key: abs(audit["recomputed"][key] - float(sidecar[key]))
                          for key in audit["recomputed"] if key in sidecar}},
        },
        "stored_identity": {"path": str(TREE / "target_identity.json"),
                            "sha256": sha256(TREE / "target_identity.json"),
                            "target_sha256": sidecar["sha256"]},
        "checkpoint": ({"path": str(run / "rqvae_best.pth"),
                        "sha256": sha256(run / "rqvae_best.pth")}
                       if (run / "rqvae_best.pth").is_file() else None),
        "read_stage3_scores": False,
        "notes": "issue930 Stage2 record before Stage3; graphm4 v28 kernel recomputed from issue553 calibration",
    }
    out = REPO / "results/research/issue930" / "STAGE2_METRICS.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    canonical = REPO / "results/stage2_RQ-VAE" / ARM / "stage2_metrics" / (digest + ".json")
    canonical.parent.mkdir(parents=True, exist_ok=True)
    canonical.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in (
        "run_id", "sid_sha256", "l1_hard_er", "l1_collision", "l2_collision", "l3_collision",
        "l1_unique", "l3_refinement_gain_bits", "codebook_occupancy", "entropy_bits",
        "l1_positive_hit_rate", "l1_negative_hit_probability",
        "conditional_log_enrichment_bits")}, indent=1))
    print(json.dumps({"kernel": {k: report["kernel"][k] for k in (
        "kernel_min", "kernel_q25", "kernel_q50", "kernel_q75", "kernel_max", "kernel_mean",
        "dynamic_range", "enhanced_share", "damped_share")}}, indent=1))
    print(canonical)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
