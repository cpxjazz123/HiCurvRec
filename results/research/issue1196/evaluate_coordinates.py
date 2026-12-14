"""Offline 32-dimensional coordinate proximity / held-out pair recovery."""
from __future__ import annotations

import numpy as np

from .balanced_forman import binary_adjacency
import graphcoord as GC


def coordinate_arrays(adjacency, item_ids) -> dict:
    return GC.build_arrays(binary_adjacency(adjacency) if adjacency.nnz == 0 else adjacency, item_ids)


def heldout_pair_metrics(adjacency, item_ids, transitions, *, k: int = 10) -> dict:
    arrays = GC.build_arrays(adjacency, np.asarray(item_ids))
    coords = np.asarray(arrays["coords"], dtype=np.float64)
    valid = np.asarray(arrays["valid"], dtype=bool)
    valid_ids = np.flatnonzero(valid)
    ranks, reciprocal = [], 0.0
    for source, target in transitions:
        source, target = int(source), int(target)
        if source >= len(coords) or target >= len(coords) or not valid[source] or not valid[target]:
            continue
        distance = np.linalg.norm(coords[valid_ids] - coords[source][None, :], axis=1)
        order = np.argsort(distance, kind="stable")
        ordered = valid_ids[order]
        positions = np.flatnonzero(ordered == target)
        if positions.size == 0:
            continue
        rank = int(positions[0]) + 1
        ranks.append(rank)
        reciprocal += 1.0 / rank
    return {
        "pairs": len(ranks),
        "hit_at_k": float(np.mean(np.asarray(ranks) <= int(k))) if ranks else None,
        "mrr": float(reciprocal / len(ranks)) if ranks else None,
        "target_coverage": float(valid.mean()),
        "rank": int(arrays["rank"]),
        "target_digest": str(arrays["content_digest"]),
    }
