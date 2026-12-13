"""Independent dense reference for the Issue #1148 per-item shape target."""
from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import connected_components


def shape_reference(cal, residual):
    r = np.asarray(residual, dtype=np.float64)
    a = np.asarray(cal['adjacency'].todense(), dtype=np.float64)
    n = a.shape[0]
    delta = np.zeros_like(r)
    degree = np.asarray(cal['degree'], dtype=np.float64)
    valid = degree > 0
    if not np.any(valid):
        return delta
    sub = a[np.ix_(valid, valid)]
    ncomp, labels_valid = connected_components(sub, directed=False)
    labels = np.full(n, -1, dtype=np.int64)
    labels[np.flatnonzero(valid)] = labels_valid
    edge_value = {(int(i), int(j)): float(v) for (i, j), v in zip(cal['edges'], cal['orth'])}
    scale = float(cal['scale']) if float(cal['scale']) > 1e-12 else 1.0
    for c in range(ncomp):
        nodes = np.flatnonzero(labels == c)
        if nodes.size == 0:
            continue
        w = np.zeros((nodes.size, nodes.size), dtype=np.float64)
        local = {int(node): k for k, node in enumerate(nodes)}
        vals = []
        for i in nodes:
            for j in np.flatnonzero(a[int(i)]):
                if int(j) <= int(i) or labels[int(j)] != c:
                    continue
                key = (int(i), int(j))
                wij = float(np.exp(np.clip(edge_value[key] / scale, -3.0, 3.0)))
                w[local[int(i)], local[int(j)]] = wij
                w[local[int(j)], local[int(i)]] = wij
                vals.append(edge_value[key])
        if not vals:
            continue
        lap = np.diag(w.sum(axis=1)) - w
        values, vectors = np.linalg.eigh(0.5 * (lap + lap.T))
        if values[-1] <= 1e-12:
            continue
        spread = float(np.std(vals))
        beta = spread / (1.0 + spread) if spread > 0 else 0.0
        if beta <= 0:
            continue
        u = np.asarray(vectors[:, -1], dtype=np.float64)
        idx = int(np.argmax(np.abs(u)))
        if u[idx] < 0:
            u = -u
        mod = u[:, None] * r[nodes]
        mod = mod - mod.mean(axis=0, keepdims=True)
        delta[nodes] = beta * mod
    return delta
