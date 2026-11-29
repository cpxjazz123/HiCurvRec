"""Issue #293: per-item structural role on the 2018 training graph + the role-curvature map.

Roles (pre-registered, closed-form): an item in at least one undirected triangle is ``triangle``;
otherwise degree >= 2 is ``wedge``; degree 1 is ``chain``; degree 0 is ``isolated``.
The role-curvature map is a constant (derivable, never tuned): triangle 1.0, wedge 0.5,
chain and isolated ``KAPPA_FLOOR`` (the Euclidean limit) — a mixed H/H-weak/E geometry.

Writes ``roles_2018.npz`` (per-item role and curvature) and ``ROLES_2018.json``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

REPO = Path("/fs04/ar57/wenyu/GeneRec")
OUT = Path(__file__).resolve().parent
N_ITEMS = 9922
KAPPA_FLOOR = 1e-3
ROLE_KAPPA = {"triangle": 1.0, "wedge": 0.5, "chain": KAPPA_FLOOR, "isolated": KAPPA_FLOOR}


def main() -> dict:
    frame = pd.read_parquet(REPO / "results/stage0_build_parquet_2018/train.parquet",
                            columns=["seen_history", "target"])
    rows = []
    for history, target in zip(frame["seen_history"].to_numpy(), frame["target"].to_numpy()):
        if history is None or len(history) == 0 or target is None:
            continue
        rows.append((int(history[-1]), int(target)))
    pairs = np.asarray(rows, dtype=np.int64)
    forward = sp.csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(N_ITEMS, N_ITEMS))
    forward.data[:] = 1.0
    und = (forward + forward.T)
    und.data[:] = 1.0
    und = und.tocsr()
    degree = np.asarray(und.sum(axis=1)).ravel()

    # triangle membership: a pair (i,j) with at least one common neighbour marks both nodes
    li, lj = und.nonzero()
    upper = li < lj
    li, lj = li[upper], lj[upper]
    in_triangle = np.zeros(N_ITEMS, dtype=bool)
    for a, b in zip(li, lj):
        if und.getrow(int(a)).multiply(und.getrow(int(b))).nnz > 0:
            in_triangle[a] = True
            in_triangle[b] = True

    role = np.full(N_ITEMS, 3, dtype=np.int64)          # isolated
    role[degree == 1] = 2                              # chain
    role[degree >= 2] = 1                              # wedge
    role[in_triangle] = 0                              # triangle
    names = ["triangle", "wedge", "chain", "isolated"]
    kappa = np.array([ROLE_KAPPA[names[r]] for r in role], dtype=np.float64)
    counts = {name: int((role == index).sum()) for index, name in enumerate(names)}
    report = {
        "schema": "genrec.issue293.roles/1",
        "items": N_ITEMS,
        "pairs": int(len(pairs)),
        "counts": counts,
        "kappa": ROLE_KAPPA,
        "degree_quantiles": [float(v) for v in np.quantile(degree, [0.25, 0.5, 0.75])],
        "assoc_sha256": hashlib.sha256(und.indices.tobytes()).hexdigest()[:16],
    }
    np.savez_compressed(OUT / "roles_2018.npz", role=role.astype(np.int64),
                        kappa=kappa.astype(np.float32), degree=degree.astype(np.int64))
    (OUT / "ROLES_2018.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"counts": counts}, indent=1))
    return report


if __name__ == "__main__":
    main()
