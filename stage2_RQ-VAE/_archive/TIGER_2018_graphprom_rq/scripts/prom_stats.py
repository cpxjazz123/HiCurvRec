"""Issue #467: relative-prominence statistics and degree-label control."""
from __future__ import annotations
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import graphprom as G

def main() -> None:
    root = G.repo_root()
    adjacency, ids = G.load_graph(root)
    prom, valid, degrees = G.prominence(adjacency)
    stats = G.prom_stats(prom, valid, degrees, adjacency)
    payload = {
        "schema": "genrec.issue467.relative_prominence/1",
        "graph_path": "assets/behavior_graph_2018/undirected.npz",
        "graph_sha256": G.GRAPH_SHA256,
        "item_ids_sha256": G.ITEMS_SHA256,
        "train_sha256": G.TRAIN_SHA256,
        "prom_sha256": G.prom_sha256(prom, valid),
        "definition": "prom(u)=|{v in N(u): deg(v)<deg(u)}|/deg(u); valid iff deg(u)>=2",
        "stats": stats,
        "degree_label_permutation": G.degree_label_permutation(adjacency),
    }
    out = root / "results" / "research" / "issue467" / "prom_stats.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(out), "valid_nodes": stats["valid_nodes"],
        "masked_nodes": stats["masked_nodes"], "isolated_nodes": stats["isolated_nodes"],
        "prom_degree_spearman": stats["prom_degree_spearman"],
        "prom_tau_spearman": stats["prom_tau_spearman"],
        "prom_truss_spearman": stats["prom_truss_spearman"],
        "permutation_changed": payload["degree_label_permutation"]["changed_rows"],
        "prom_sha256": payload["prom_sha256"],
    }, indent=2))

if __name__ == "__main__":
    main()
