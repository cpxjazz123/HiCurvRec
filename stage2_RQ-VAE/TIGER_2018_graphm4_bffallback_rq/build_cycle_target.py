"""Build the deterministic issue #1195 cycle-weight target; no training."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

import graphcoord as GC
import graphm4 as GM4


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    root = GC.repo_root()
    adjacency = GC.load_adjacency()
    item_ids = np.load(root / "assets/behavior_graph_2018/item_ids.npy", allow_pickle=False)
    payload = GM4.build_arrays(adjacency, item_ids)
    relative = Path(*GM4.TARGET_REL)
    target = root / relative
    GC.save_arrays(target, payload)
    motif = GM4.four_cycle_edge_weights(adjacency)
    upper = sparse.triu(motif, k=1)
    weights = upper.data
    valid = np.asarray(payload["valid"], dtype=bool)
    stats = {
        "schema": GM4.TARGET_SCHEMA,
        "target_path": str(relative),
        "target_sha256": sha256(target),
        "target_digest": str(payload["content_digest"]),
        "nodes": int(adjacency.shape[0]),
        "edges_original_undirected": int(GM4.binary_adjacency(adjacency).nnz // 2),
        "edges_cycle_undirected": int(motif.nnz // 2),
        "cycle_weight_sum": float(upper.sum()),
        "cycle_weight_min": float(weights.min()) if weights.size else 0.0,
        "cycle_weight_max": float(weights.max()) if weights.size else 0.0,
        "cycle_weight_mean": float(weights.mean()) if weights.size else 0.0,
        "cycle_weight_quantiles": {
            name: float(np.quantile(weights, q)) if weights.size else 0.0
            for name, q in (("p50", 0.50), ("p90", 0.90), ("p99", 0.99))
        },
        "cycle_weight_top": [
            {"weight": int(weight), "edges": int(count)}
            for weight, count in sorted(
                zip(*np.unique(weights, return_counts=True)), key=lambda pair: -pair[0]
            )[:10]
        ],
        "valid_nodes": int(valid.sum()),
        "masked_nodes": int((~valid).sum()),
        "coverage": float(valid.mean()),
        "rank": int(GM4.RANK),
        "seed": int(GM4.SEED),
        "second_order": float(GM4.SECOND_ORDER),
    }
    stats_path = root / "results/research/issue1195/cycle_motif_stats.json"
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
