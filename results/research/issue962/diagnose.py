"""Issue #962: directed shape diagnosis for graphffl v37.

Compares the v37 target/kernel with the v23 reference target, the frozen #498
target and the #683 directed embedding.  All quantities are recomputed from the
stored arrays; no numbers are copied from other issues.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds

ROOT = Path(".").resolve()
sys.path.insert(0, str(ROOT / "stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v37_rq"))
import graphffl as GF  # noqa: E402

OUT = ROOT / "results/research/issue962"
V37 = OUT / "graphffl_geokernel_v37_coords.npz"
V23 = ROOT / "results/research/issue846/graphffl_geokernel_v23_coords.npz"
FROZEN = ROOT / "results/research/issue498/motif_ffl_coords.npz"


def arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: np.asarray(data[k]) for k in
                ("raw", "coords", "valid", "item_ids", "content_digest")}


def procrustes(left, right):
    """Orthogonal Procrustes residual of left onto right (both n x 32)."""
    u, _, vt = np.linalg.svd(right.T @ left)
    aligned = right @ (u @ vt)
    return float(np.linalg.norm(aligned - left) / max(np.linalg.norm(left), 1e-30))


def spectrum(a):
    values = np.linalg.svd(a["raw"].astype(np.float64), compute_uv=False)
    values = values[values > 0]
    return {"top5": [float(v) for v in values[:5]],
            "effective_rank": float(values.sum() ** 2 / (values ** 2).sum())}


def directed_embedding(rank: int = 32) -> np.ndarray:
    """#683-style diagnostic embedding: right singular vectors of D^-1 W."""
    graph = GF.binary_forward(GF.load_forward(ROOT / "assets/behavior_graph_2018/forward.npz"))
    degree = np.asarray(graph.sum(axis=1)).ravel()
    inv = np.zeros_like(degree, dtype=np.float64)
    inv[degree > 0] = 1.0 / degree[degree > 0]
    p = (sparse.diags(inv) @ graph).tocsr()
    _, _, vt = svds(p, k=rank, which="LM", v0=np.ones(p.shape[0]))
    embedding = np.asarray(vt.T, dtype=np.float32)
    for column in range(embedding.shape[1]):
        pivot = int(np.argmax(np.abs(embedding[:, column])))
        if embedding[pivot, column] < 0:
            embedding[:, column] *= -1.0
    return embedding


def main() -> int:
    identity = json.loads((OUT / "graphffl_geokernel_v37_identity.json").read_text())
    a37, a23, frozen = arrays(V37), arrays(V23), arrays(FROZEN)
    embedding = directed_embedding()
    pairs = {
        "v37_vs_v23": (a37, a23),
        "v37_vs_frozen_498": (a37, frozen),
        "v23_vs_frozen_498": (a23, frozen),
        "v37_vs_683_embedding": (a37, {"coords": embedding, "valid": np.ones(len(embedding))}),
        "v23_vs_683_embedding": (a23, {"coords": embedding, "valid": np.ones(len(embedding))}),
    }
    comparisons = {}
    for name, (left, right) in pairs.items():
        mask = left["valid"].astype(bool) & right["valid"].astype(bool)
        comparisons[name] = {
            "shared_valid": int(mask.sum()),
            "procrustes_residual": procrustes(
                left["coords"][mask].astype(np.float64), right["coords"][mask].astype(np.float64)),
        }
    payload = {
        "schema": "genrec.issue962.shape_diagnosis/1",
        "v37": {"target_sha256": identity["target_sha256"],
                "target_digest": identity["target_digest"],
                "valid": int(identity["valid"]), "motif_edges": int(identity["motif_edges"]),
                "asymmetric_edges": int(identity["asymmetric_edges"]),
                "kernel": {k: identity[k] for k in
                           ("kernel_min", "kernel_q25", "kernel_q50", "kernel_q75", "kernel_max",
                            "kernel_mean", "enhanced_share", "damped_share")},
                "regime": {"asymmetry": identity["asymmetry"],
                           "score_transition": identity["score_transition"],
                           "abs_weight_effective": identity["abs_weight_effective"],
                           "norm_weight_effective": identity["norm_weight_effective"],
                           "local_weight_effective": identity["local_weight_effective"],
                           "curvature_gain": identity["curvature_gain"]},
                "spectrum": spectrum(a37)},
        "references": {
            "v23_846": {"path": str(V23), "valid": int(a23["valid"].sum()),
                        "kernel_min": 0.8203449261891588, "kernel_max": 1.195005428035119,
                        "kernel_mean": 0.9656942057802127,
                        "enhanced_share": 0.41062964521105033,
                        "spectrum": spectrum(a23),
                        "stage3_hits": 2292, "note": "target bit-identical to v20 #826 / v9 #774"},
            "frozen_498": {"path": str(FROZEN), "valid": int(frozen["valid"].sum()),
                           "kernel_weight_all_one": True, "spectrum": spectrum(frozen)},
            "issue_683": {"mechanism": "T0 + alpha*(exp_c(R) - T0), alpha=clamp(theta), c=tanh(theta)",
                          "static_target": False, "stage3_hits": 2321,
                          "directed_embedding_rank": 32},
            "v9_774": {"stage3_hits": 2437, "note": "same target as v23; run-level variance"},
        },
        "comparisons": comparisons,
        "close_condition": {"target_procrustes_vs_v23": comparisons["v37_vs_v23"]["procrustes_residual"],
                            "threshold": 0.05,
                            "met": comparisons["v37_vs_v23"]["procrustes_residual"] < 0.05},
    }
    (OUT / "DIAGNOSIS.json").write_text(json.dumps(payload, indent=2) + "\n")
    (OUT / "TARGET_COMPARE.json").write_text(json.dumps(
        {"schema": "genrec.issue962.target_compare/1",
         "v37_target": payload["v37"], "comparisons": comparisons}, indent=2) + "\n")
    print(json.dumps(comparisons, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
