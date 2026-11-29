"""Rebuild the per-item curvature table for the 2018 dataset.

Same rule as issue #167: kappa_i = (1 - u_i) / mean(1 - u), where u_i is the mean of the
item's incident edges' Ollivier-Ricci curvature u on the training behaviour graph
(standard ORC, lazy random walk), normalised so mean(kappa) = 1.  The 2023 table is the
2023 graph's; applying it to 2018 ids aliased different items and broke the behaviour loss.
"""
from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from GraphRicciCurvature.OllivierRicci import OllivierRicci

REPO = Path(__file__).resolve().parents[3]
TRAIN = REPO / "results" / "stage0_build_parquet_2018" / "train.parquet"
OUT = REPO / "results" / "research" / "issue167" / "kappa_2018.json"


def main() -> None:
    frame = pd.read_parquet(TRAIN, columns=["user", "history", "target"])
    graph = nx.Graph()
    sessions = frame.groupby("user").agg({"history": "last", "target": "last"})
    for history, target in zip(sessions["history"], sessions["target"]):
        seq = list(int(x) for x in history) + [int(target)]
        for a, b in zip(seq[:-1], seq[1:]):
            if a != b:
                graph.add_edge(int(a), int(b))
    print("nodes", graph.number_of_nodes(), "edges", graph.number_of_edges())
    orc = OllivierRicci(graph, alpha=0.5, verbose="ERROR")
    orc.compute_ricci_curvature()
    curvature = orc.G
    incident: dict[int, list[float]] = {}
    for a, b, data in curvature.edges(data=True):
        u = float(data["ricciCurvature"])
        incident.setdefault(int(a), []).append(u)
        incident.setdefault(int(b), []).append(u)
    u_item = {node: float(np.mean(values)) for node, values in incident.items()}
    edges = np.array([1.0 - u for u in u_item.values()], dtype=float)
    mean_frozen = float(edges.mean())
    kappa = {str(node): float((1.0 - u) / mean_frozen) for node, u in u_item.items()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"kappa": kappa, "mean_frozen": mean_frozen}, sort_keys=True))
    values = np.array(list(kappa.values()))
    print("items", len(kappa), "mean(kappa)=%.6f" % values.mean(),
          "mean|k-1|=%.4f" % np.abs(values - 1).mean(),
          "quartiles", np.round(np.quantile(values, [0.25, 0.5, 0.75]).tolist(), 4))


if __name__ == "__main__":
    main()
