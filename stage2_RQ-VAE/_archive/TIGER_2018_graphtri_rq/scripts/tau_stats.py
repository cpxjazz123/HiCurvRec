"""Write the issue #456 tau diagnostics from the frozen 2018 graph only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphtri as G  # noqa: E402

OUT = TREE.parents[1] / "results" / "research" / "issue456" / "tau_stats.json"


def main() -> None:
    graph, item_ids = G.load_graph()
    tau, mask, degree = G.triangle_closure(graph)
    stats = G.tau_stats(tau, mask, degree)
    payload = {
        "schema": "genrec.issue456.tau_stats/1",
        "candidate_tree": "stage2_RQ-VAE/TIGER_2018_graphtri_rq",
        "graph_sha256": G.GRAPH_SHA256,
        "item_ids_sha256": G.ITEM_IDS_SHA256,
        "train_sha256": G.TRAIN_SHA256,
        "nodes": int(graph.shape[0]),
        "undirected_edges": int(graph.nnz // 2),
        "tau_sha256": G.tau_sha256(tau, mask),
        "eta": G.ETA,
        "stats": stats,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: payload[key] for key in ("nodes", "undirected_edges", "tau_sha256", "stats")}, indent=2))


if __name__ == "__main__":
    main()
