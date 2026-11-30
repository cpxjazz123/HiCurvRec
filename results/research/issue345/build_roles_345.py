"""Issue #345: freeze the local-topology role labels (training graph) + the held-out diagnostics."""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import scipy.sparse as sp

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
N = 9922
SEED = 42
HELD_OUT_USERS = 0.10
ROLES = ("tri_out", "tri_mid", "chain_head", "chain_mid", "chain_tail",
         "common_pred", "common_succ")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def graph_from_pairs(pairs: np.ndarray) -> sp.csr_matrix:
    a = pairs[:, 0]; b = pairs[:, 1]
    m = sp.coo_matrix((np.ones(len(a), dtype=np.float32), (a, b)), shape=(N, N)).tocsr()
    m.data[:] = 1.0
    return m


def roles(mat: sp.csr_matrix, deg: np.ndarray) -> tuple[np.ndarray, dict]:
    a = mat.astype(np.float32)
    at = a.T.tocsr()
    two = (a @ a).tocsr()
    two_bin = two.copy()
    two_bin.data[:] = 1.0
    out_deg = np.asarray(a.sum(axis=1)).ravel()
    in_deg = np.asarray(at.sum(axis=1)).ravel()
    # tri_out: sum_j A[i,j] * (A@A)[j,i]
    tri_out = np.asarray(a.multiply(two.T).sum(axis=1)).ravel()
    # tri_mid: i is the middle: sum_j A[j,i] * (A@A)[i,j]
    tri_mid = np.asarray(at.multiply(two).sum(axis=1)).ravel()
    # the two-hop pairs without a direct edge: B = bin(A@A) & ~A (i != k)
    b = two_bin - two_bin.multiply(a)
    b.eliminate_zeros()
    chain_head = np.asarray(b.sum(axis=1)).ravel()          # the head i of a 2-hop, no direct
    chain_tail = np.asarray(b.T.sum(axis=1)).ravel()        # the tail k
    # chain_mid: deg_out(j)*in_deg(j) - sum_i A[i,j]*(A A^T)[i,j]
    aat = (a @ a.T).tocsr()
    chain_mid = out_deg * in_deg - np.asarray(at.multiply(aat).sum(axis=1)).ravel()
    # common_pred: sum_{x: x->i} (out_deg(x) - 1); common_succ: sum_{x: i->x} (in_deg(x) - 1)
    common_pred = np.asarray(a.T @ (out_deg - 1.0)).ravel()
    common_succ = np.asarray(a @ (in_deg - 1.0)).ravel()
    counts = np.stack([tri_out, tri_mid, chain_head, chain_mid, chain_tail,
                       common_pred, common_succ], axis=1)
    counts = np.maximum(counts, 0.0)
    return counts, {"out_deg": out_deg, "in_deg": in_deg}


def main() -> int:
    frame = pq.read_table(REPO / "results/stage0_build_parquet_2018/train.parquet",
                          columns=["user", "history", "target"]).to_pylist()
    rng = np.random.default_rng(SEED)
    users = sorted({str(r["user"]) for r in frame})
    held = set(rng.choice(users, size=max(1, int(round(len(users) * HELD_OUT_USERS))),
                          replace=False).tolist())
    train_pairs, held_pairs = [], []
    for r in frame:
        h = [int(x) for x in (r["history"] or [])]
        seq = list(zip(h[:-1], h[1:])) + ([(h[-1], int(r["target"]))] if h else [])
        (held_pairs if str(r["user"]) in held else train_pairs).extend(seq)
    tp = np.asarray([p for p in train_pairs if p[0] != p[1]], dtype=np.int64)
    hp = np.asarray([p for p in held_pairs if p[0] != p[1]], dtype=np.int64)
    a_train = graph_from_pairs(tp)
    a_full = graph_from_pairs(np.vstack([tp, hp]))
    cnt_train, d_train = roles(a_train, None)
    freq = np.bincount(tp[:, 0], minlength=N).astype(np.float64)
    degree = d_train["out_deg"] + d_train["in_deg"]
    # the pre-registered support: count >= 1 and undirected degree >= 2
    # the degree/frequency quartile strata drive the per-role support thresholds (pre-registered:
    # the threshold in a stratum = the median of the stratum's non-zero role counts, at least 1)
    dq = np.quantile(degree, [0.25, 0.5, 0.75])
    fq = np.quantile(freq, [0.25, 0.5, 0.75])
    strata = np.searchsorted(dq, degree, side="right") * 4 + np.searchsorted(fq, freq, side="right")
    thr = np.ones((len(ROLES), int(strata.max()) + 1), dtype=np.float64)
    for r in range(len(ROLES)):
        for st in np.unique(strata):
            m = strata == st
            nz = cnt_train[m, r][cnt_train[m, r] > 0]
            if len(nz):
                thr[r, st] = max(1.0, float(np.median(nz)))
    degree_ok = degree >= 2
    labels = (cnt_train >= thr[:, strata].T) & degree_ok[:, None]
    labels = labels.astype(np.int8)
    pos = labels.sum(axis=0)
    # the held-out diagnostic labels: the full-graph roles for the held-out users' items
    cnt_full, d_full = roles(a_full, None)
    held_items = np.unique(hp)
    held_deg = (d_full["out_deg"] + d_full["in_deg"])[held_items]
    held_strata = np.searchsorted(dq, held_deg, side="right") * 4 + np.searchsorted(
        fq, freq[held_items], side="right")
    held_labels = ((cnt_full[held_items] >= thr[:, held_strata].T) &
                   (held_deg >= 2)[:, None]).astype(np.int8)
    stats = {"schema": "genrec.issue345.roles/1", "train_pairs": int(len(tp)),
             "heldout_pairs": int(len(hp)), "heldout_users": len(held),
             "heldout_items": int(len(held_items)),
             "roles": list(ROLES),
             "pos_counts": {r: int(pos[i]) for i, r in enumerate(ROLES)},
             "pos_rates": {r: float(pos[i] / N) for i, r in enumerate(ROLES)},
             "strata": int(strata.max()) + 1,
             "thresholds": thr.tolist(),
             "train_input_sha256": sha(REPO / "results/stage0_build_parquet_2018/train.parquet")}
    np.savez_compressed(OUT / "roles_345.npz", labels=labels, counts=cnt_train.astype(np.float32),
                        thresholds=thr.astype(np.float32),
                        degree=degree.astype(np.int64), freq=freq.astype(np.int64),
                        strata=strata.astype(np.int64), heldout_items=held_items,
                        heldout_labels=held_labels,
                        heldout_counts=cnt_full[held_items].astype(np.float32))
    (OUT / "ROLES_345.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
