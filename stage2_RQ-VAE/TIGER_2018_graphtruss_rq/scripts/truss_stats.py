"""Issue #466: strongest-edge truss statistics and edge permutation control."""
from __future__ import annotations

import json
from pathlib import Path
import sys

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphtruss as G  # noqa: E402


def main() -> None:
    root = G.repo_root()
    adjacency, ids = G.load_graph(root)
    support, maxsup, truss, valid, degrees = G.edge_support(adjacency)
    stats = G.truss_stats(truss, valid, degrees, support, adjacency)
    payload = {
        "schema": "genrec.issue466.strongest_edge_truss/1",
        "graph_path": "assets/behavior_graph_2018/undirected.npz",
        "graph_sha256": G.GRAPH_SHA256,
        "item_ids_sha256": G.ITEMS_SHA256,
        "train_sha256": G.TRAIN_SHA256,
        "truss_sha256": G.truss_sha256(truss, valid),
        "definition": "support(u,v)=|N(u)∩N(v)|; truss(u)=max_v support(u,v)/max(1,deg(u)-1)",
        "stats": stats,
        "edge_permutation_control": G.edge_permutation_control(adjacency),
    }
    out = root / "results" / "research" / "issue466" / "truss_stats.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(out),
        "valid_nodes": stats["valid_nodes"],
        "masked_nodes": stats["masked_nodes"],
        "isolated_nodes": stats["isolated_nodes"],
        "truss_degree_spearman": stats["truss_degree_spearman"],
        "truss_tau_spearman": stats["truss_tau_spearman"],
        "permutation_changed": payload["edge_permutation_control"]["changed_rows"],
        "permutation_mean_abs_delta": payload["edge_permutation_control"]["mean_abs_delta"],
        "truss_sha256": payload["truss_sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
