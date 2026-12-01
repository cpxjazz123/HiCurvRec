"""Real-data verification of the issue #369 transition graph.

External to the candidate tree on purpose: the tree must not rebuild the graph from the
training parquet (CLAUDE.md §89b). This evidence script runs the builder's production
functions on the frozen files and checks the issue-stated SHA and counts.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "stage2_RQ-VAE/TIGER_2018_hop2diff_rq"))
import hop2diff as H  # noqa: E402

TRAIN = REPO / "results/stage0_build_parquet_2018/train.parquet"
ITEMS = REPO / "results/stage0_build_parquet_2018/items.parquet"


def main() -> None:
    items = pd.read_parquet(ITEMS)
    n_items = len(items)
    frame = pd.read_parquet(TRAIN)
    longest = frame.loc[frame.assign(hlen=frame["seen_history"].map(len)).groupby("user")["hlen"].idxmax()]
    sequences = [list(history) + [int(target)]
                 for history, target in zip(longest["seen_history"].to_numpy(),
                                            longest["target"].to_numpy(dtype="int64"))]
    edges = H.transition_edges(sequences, n_items)
    sha = H.graph_digest(edges)
    nodes = {int(x) for x in edges[:, :2].reshape(-1)}
    result = {
        "n_items": n_items,
        "edges": int(edges.shape[0]),
        "nodes_with_edge": len(nodes),
        "isolated": n_items - len(nodes),
        "total_weight": int(edges[:, 2].sum()),
        "graph_sha256": sha,
        "expected_sha256": H.GRAPH_SHA256,
        "pass": sha == H.GRAPH_SHA256,
    }
    print(json.dumps(result, indent=1))
    if not result["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
