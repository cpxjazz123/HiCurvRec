"""Write issue #460 k-core/role diagnostics from the frozen 2018 graph only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphcore as GC  # noqa: E402

OUT = TREE.parents[1] / "results" / "research" / "issue460" / "role_stats.json"


def main() -> None:
    graph, ids = GC.load_graph()
    core = GC.core_numbers(graph)
    degree = graph.sum(axis=1).A1.astype(int)
    role, mask = GC.shell_role(core, degree)
    payload = {
        "schema": "genrec.issue460.role_stats/1",
        "candidate_tree": "stage2_RQ-VAE/TIGER_2018_graphcore_rq",
        "graph_sha256": GC.GRAPH_SHA256,
        "item_ids_sha256": GC.ITEM_IDS_SHA256,
        "train_sha256": GC.TRAIN_SHA256,
        "nodes": int(graph.shape[0]),
        "undirected_edges": int(graph.nnz // 2),
        "core_sha256": GC.role_sha256(role.astype(float), mask),
        "eta": GC.ETA,
        "stats": GC.role_stats(core, role, mask, degree),
        "rolebar_control": GC.rolebar_probe(role, degree.astype(float), mask),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: payload[key] for key in ("nodes", "undirected_edges", "core_sha256", "stats")}, indent=2))


if __name__ == "__main__":
    main()
