"""Issue #1141 offline L1 curvature-partition diagnostic (training-only, no run)."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "stage2_RQ-VAE").is_dir() and (p / "results").is_dir())
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphrecip_v59_l1curv_rq"
sys.path.insert(0, str(TREE))
import l1curv as LC  # noqa: E402

OUT = Path(__file__).resolve().parent
BASE_SID = ROOT / "results/stage2_RQ-VAE/TIGER_2018_graphrecip_k64_base_rq/item_sids.json"
TARGET = ROOT / "results/research/issue956/graphrecip_k64_base_coords.npz"
EMB = ROOT / "stage1_GeneEmbedding/output_2018/sentence_t5.npy"
PROTOCOL = OUT / "PREREGISTRATION.md"
SEED = 42
PCA_DIM = 128


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


def moved_set(labels: np.ndarray, base: np.ndarray, active: np.ndarray) -> set[int]:
    return set(np.flatnonzero((labels != base) & active).tolist())


def jaccard(a: set[int], b: set[int]) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 1.0


def main() -> None:
    t0 = time.time()
    required = [BASE_SID, TARGET, EMB, ROOT.joinpath(*LC.GRAPH_REL), PROTOCOL]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise SystemExit("missing host assets: " + ", ".join(missing))
    payload = json.loads(BASE_SID.read_text())
    base_full = np.asarray([payload[str(i)] for i in range(len(payload))], dtype=np.int64)
    base_l1 = base_full[:, 0]
    with np.load(TARGET, allow_pickle=False) as data:
        valid = np.asarray(data["valid"]).astype(bool)
    if valid.shape != base_l1.shape:
        raise SystemExit("valid mask and SID disagree")
    embeddings = np.load(EMB, allow_pickle=False).astype(np.float32)
    from sklearn.decomposition import PCA

    pca = PCA(n_components=PCA_DIM, whiten=True, random_state=SEED).fit_transform(embeddings).astype(np.float64)
    graph = LC.load_reciprocal_graph(ROOT)
    edges = LC.forman_edges(graph)
    LC.assert_degree_orthogonal(edges)
    active = valid.copy()
    active_buckets = np.unique(base_l1[active])
    centers = np.full((256, pca.shape[1]), 1e6, dtype=np.float64)
    for bucket in active_buckets:
        idx = np.flatnonzero(base_l1 == bucket)
        centers[int(bucket)] = pca[idx].mean(axis=0)
    eta = LC.derive_eta(LC.pairwise_sq_distances(pca, centers), edges["cut_cost"], active)
    main = LC.diagnose(pca, centers, base_l1, edges, graph, eta=eta, active=active, gate=False)
    main_labels = main.pop("labels")
    base_cut = LC.cut_value(base_l1, edges)
    moved_main = moved_set(main_labels, base_l1, active)
    incident_sum = np.zeros(len(base_l1), dtype=np.float64)
    incident_count = np.zeros(len(base_l1), dtype=np.float64)
    np.add.at(incident_sum, edges["rows"], edges["fhat"])
    np.add.at(incident_sum, edges["cols"], edges["fhat"])
    np.add.at(incident_count, edges["rows"], 1.0)
    np.add.at(incident_count, edges["cols"], 1.0)
    incident = incident_sum / np.maximum(incident_count, 1.0)
    moved_idx = np.asarray(sorted(moved_main), dtype=np.int64)
    active_vals = incident[active]
    q25, q75 = np.quantile(active_vals, [0.25, 0.75])
    main["curvature_consistency"] = {
        "moved_mean_incident_fhat": float(incident[moved_idx].mean()) if moved_idx.size else None,
        "active_mean_incident_fhat": float(active_vals.mean()),
        "moved_mean_abs_incident_fhat": float(np.abs(incident[moved_idx]).mean()) if moved_idx.size else None,
        "active_mean_abs_incident_fhat": float(np.abs(active_vals).mean()),
        "moved_top_quartile_fraction": float(np.mean(incident[moved_idx] >= q75)) if moved_idx.size else None,
        "moved_bottom_quartile_fraction": float(np.mean(incident[moved_idx] <= q25)) if moved_idx.size else None,
        "active_fhat_q25": float(q25),
        "active_fhat_q75": float(q75),
    }

    rng = np.random.default_rng(SEED)
    cut = np.asarray(edges["cut_cost"], dtype=np.float64)
    global_edges = dict(edges)
    global_edges["cut_cost"] = cut[rng.permutation(len(cut))]
    _, inv = np.unique(edges["strata"], axis=0, return_inverse=True)
    matched = cut.copy()
    for stratum in np.unique(inv):
        idx = np.flatnonzero(inv == stratum)
        matched[idx] = cut[rng.permutation(idx)]
    matched_edges = dict(edges)
    matched_edges["cut_cost"] = matched

    controls = {}
    for name, control_edges in (("global_shuffle", global_edges), ("degree_matched", matched_edges)):
        result = LC.diagnose(pca, centers, base_l1, control_edges, graph, eta=eta, active=active, gate=False)
        labels = result.pop("labels")
        moved = moved_set(labels, base_l1, active)
        original_cut = LC.cut_value(labels, edges)
        controls[name] = {
            **result,
            "cut_reduction_own": float(result["cut_reduction"]),
            "cut_reduction_original": float((base_cut - original_cut) / base_cut) if base_cut > 0 else 0.0,
            "jaccard_moved": float(jaccard(moved_main, moved)),
            "moved_items": len(moved),
        }

    active_degree = np.asarray(graph.sum(axis=1)).ravel()[active]
    gate = {
        "support_items": int(active.sum()),
        "support_edges": int(edges["n_edges"]),
        "reassigned_fraction": float(main["reassigned_fraction"]),
        "cut_reduction": float(main["cut_reduction"]),
        "control_max_cut_reduction": max(controls[k]["cut_reduction_own"] for k in controls),
        "jaccard_global_shuffle": controls["global_shuffle"]["jaccard_moved"],
        "jaccard_degree_matched": controls["degree_matched"]["jaccard_moved"],
    }
    gate["advantage"] = gate["cut_reduction"] - gate["control_max_cut_reduction"]
    support_ok = gate["support_items"] >= 100 and gate["support_edges"] >= 100
    if not support_ok:
        conclusion = "COVERAGE_INSUFFICIENT"
    elif gate["reassigned_fraction"] > LC.MAX_REASSIGN_FRACTION:
        conclusion = "UNSTABLE"
    elif (LC.MIN_REASSIGN_FRACTION <= gate["reassigned_fraction"] <= LC.MAX_REASSIGN_FRACTION
          and gate["cut_reduction"] >= LC.MIN_CUT_REDUCTION
          and gate["advantage"] >= 0.02
          and gate["jaccard_global_shuffle"] <= 0.8
          and gate["jaccard_degree_matched"] <= 0.8):
        conclusion = "WORTH_PILOT"
    else:
        conclusion = "NO_EVIDENCE"
    result = {
        "schema": "genrec.issue1141.l1curv_prior/1",
        "issue": 1141,
        "protocol_sha256": sha256(PROTOCOL),
        "inputs": {
            "base_sid": {"path": str(BASE_SID.relative_to(ROOT)), "sha256": sha256(BASE_SID)},
            "target": {"path": str(TARGET.relative_to(ROOT)), "sha256": sha256(TARGET)},
            "embeddings": {"path": str(EMB.relative_to(ROOT)), "sha256": sha256(EMB)},
            "graph": {"path": "/".join(LC.GRAPH_REL), "sha256": LC.GRAPH_SHA256},
        },
        "embedding_proxy": {"space": "PCA-128 whitened Stage1 embeddings", "random_state": SEED},
        "graph": {
            "n_edges": int(edges["n_edges"]),
            "n_nodes": int(np.count_nonzero(np.asarray(graph.sum(axis=1)).ravel())),
            "scale": float(edges["scale"]),
            "rho_cut_degree": edges["rho_cut_degree"],
            "clip_fraction": float(edges["clip_fraction"]),
            "uniform_curvature": bool(edges["uniform_curvature"]),
        },
        "eta": float(eta),
        "active_items": int(active.sum()),
        "base_l1_unique": int(len(np.unique(base_l1))),
        "main": {**main, "active_mean_degree": float(active_degree.mean())},
        "controls": controls,
        "gate": gate,
        "conclusion": conclusion,
        "wall_seconds": time.time() - t0,
    }
    (OUT / "L1_CURV_PRIOR.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        "# Issue #1141 L1 curvature partition diagnostic",
        "",
        f"Protocol `{result['protocol_sha256']}`; audit only, no training.",
        "",
        f"- graph edges `{edges['n_edges']}`, nodes `{result['graph']['n_nodes']}`; "
        f"rho(cut, degree) `{edges['rho_cut_degree']:.6f}`; clip `{edges['clip_fraction']:.6f}`.",
        f"- eta `{eta:.6f}`; active items `{active.sum()}`; base L1 unique `{result['base_l1_unique']}`.",
        f"- moved mean incident Fhat `{main['curvature_consistency']['moved_mean_incident_fhat']:.6f}` vs active `{main['curvature_consistency']['active_mean_incident_fhat']:.6f}`; top-quartile share `{main['curvature_consistency']['moved_top_quartile_fraction']:.6f}`.",
        "",
        "| run | cut reduction | original-cut reduction | reassigned | fraction | Jaccard moved |",
        "|---|---:|---:|---:|---:|---:|",
        f"| curvature | {main['cut_reduction']:.6f} | {main['cut_reduction']:.6f} | {main['reassigned_items']} | {main['reassigned_fraction']:.6f} | 1.000000 |",
        f"| global shuffle | {controls['global_shuffle']['cut_reduction_own']:.6f} | {controls['global_shuffle']['cut_reduction_original']:.6f} | {controls['global_shuffle']['moved_items']} | {controls['global_shuffle']['reassigned_fraction']:.6f} | {controls['global_shuffle']['jaccard_moved']:.6f} |",
        f"| degree matched | {controls['degree_matched']['cut_reduction_own']:.6f} | {controls['degree_matched']['cut_reduction_original']:.6f} | {controls['degree_matched']['moved_items']} | {controls['degree_matched']['reassigned_fraction']:.6f} | {controls['degree_matched']['jaccard_moved']:.6f} |",
        "",
        f"**{conclusion}**",
    ]
    (OUT / "L1_CURV_PRIOR.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: result[k] for k in ("eta", "conclusion", "gate")}, indent=2))


if __name__ == "__main__":
    main()
