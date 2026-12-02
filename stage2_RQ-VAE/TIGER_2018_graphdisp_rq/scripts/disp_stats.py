"""Issue #465: emit neighbour-degree dispersion and control statistics."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import sys

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphdisp as G  # noqa: E402


def main() -> None:
    root = G.repo_root()
    adjacency, ids = G.load_graph(root)
    disp, valid, degrees = G.dispersion(adjacency)
    stats = G.disp_stats(disp, valid, degrees)
    payload = {
        "schema": "genrec.issue465.neighbor_degree_dispersion/1",
        "graph_path": "assets/behavior_graph_2018/undirected.npz",
        "graph_sha256": G.GRAPH_SHA256,
        "item_ids_sha256": G.ITEMS_SHA256,
        "train_sha256": G.TRAIN_SHA256,
        "identity_is_contiguous": bool(
            len(ids) == adjacency.shape[0]
            and (ids == np.arange(len(ids))).all()
        ),
        "disp_sha256": G.disp_sha256(disp, valid),
        "definition": "disp(u) = std(deg(v), v in N(u)) / max(1, mean(deg(v))); valid iff deg(u)>=2",
        "stats": stats,
        "neighbor_permutation_control": G.neighbor_permutation_control(adjacency),
        "degree_replacement_control": G.degree_replacement_control(disp, degrees, valid),
    }
    out = root / "results" / "research" / "issue465" / "disp_stats.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(out),
        "valid_nodes": stats["valid_nodes"],
        "masked_nodes": stats["masked_nodes"],
        "disp_degree_spearman": stats["disp_degree_spearman"],
        "local_changed": payload["neighbor_permutation_control"]["local_multiset"]["changed_rows"],
        "global_changed": payload["neighbor_permutation_control"]["global_degree_labels"]["changed_rows"],
        "degree_replacement_changed": payload["degree_replacement_control"]["changed_rows"],
        "disp_sha256": payload["disp_sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
