"""Issue #312: the auxiliary L2-label table with curvature/co-occurrence matched weights."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

REPO = Path("/fs04/ar57/wenyu/GeneRec")
OUT = Path(__file__).resolve().parent
B_SID = REPO / "results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq/result/item_sids.json"
WEIGHTS = REPO / "results/research/issue291/weights_2018.npz"
N_ITEMS = 9922


def main() -> int:
    frame = pd.read_parquet(REPO / "results/stage0_build_parquet_2018/train.parquet",
                            columns=["seen_history", "target"])
    pairs = []
    for history, target in zip(frame["seen_history"].to_numpy(), frame["target"].to_numpy()):
        if history is None or len(history) == 0 or target is None:
            continue
        pairs.append((int(history[-1]), int(target)))
    pairs = np.asarray(pairs, dtype=np.int64)
    multiplicity = Counter(map(tuple, pairs.tolist()))
    b_sid = json.loads(B_SID.read_text())
    b_l1 = np.array([b_sid[str(i)][0] for i in range(N_ITEMS)], dtype=np.int64)
    b_l2 = np.array([b_sid[str(i)][1] for i in range(N_ITEMS)], dtype=np.int64)
    legal = np.zeros((256, 256), dtype=bool)
    for i in range(N_ITEMS):
        legal[b_l1[i], b_l2[i]] = True
    legal_counts = legal.sum(axis=1)
    print("L1 codes with legal L2:", int((legal_counts > 0).sum()),
          "mean legal:", float(legal_counts[legal_counts > 0].mean()))

    forward = sp.csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                            shape=(N_ITEMS, N_ITEMS))
    forward.data[:] = 1.0
    und = (forward + forward.T)
    und.data[:] = 1.0
    degree = np.asarray(und.sum(axis=1)).ravel()
    quantiles = np.quantile(degree[degree > 0], [0.25, 0.5, 0.75])
    deg_bucket = np.digitize(degree, quantiles)

    table = np.load(WEIGHTS)
    order = np.argsort(table["key"], kind="stable")
    keys = table["key"][order]
    curvature = table["curvature"][order]

    def pair_curvature(i: int, j: int) -> float:
        lo, hi = (i, j) if i < j else (j, i)
        key = lo * N_ITEMS + hi
        position = int(np.searchsorted(keys, key))
        if position < len(keys) and keys[position] == key:
            value = float(curvature[position])
            if np.isfinite(value):
                return value
        return float("nan")

    # strata: (cooc strength bucket, anchor local-structure bucket, target L1)
    count = np.array([multiplicity[(int(a), int(t))] for a, t in pairs], dtype=np.int64)
    strata = {}
    for index, (a, t) in enumerate(pairs):
        key = (int(min(count[index], 3)), int(deg_bucket[int(a)]), int(b_l1[int(t)]))
        strata.setdefault(key, []).append(index)

    w_curv = np.full(len(pairs), 0.5, dtype=np.float64)
    w_cooc = np.full(len(pairs), 0.5, dtype=np.float64)
    stratum_id = np.full(len(pairs), -1, dtype=np.int64)
    for sid, key in enumerate(sorted(strata)):
        for member in strata[key]:
            stratum_id[member] = sid
    missing_curv = 0

    def _quantile_ranks(values: np.ndarray) -> np.ndarray:
        order = np.argsort(values, kind="stable")
        positions = np.empty(len(values))
        positions[order] = np.arange(len(values))
        return positions / max(len(values) - 1, 1)

    for key, members in strata.items():
        curv = np.array([pair_curvature(*pairs[i]) for i in members])
        valid = np.isfinite(curv)
        missing_curv += int((~valid).sum())
        # the same distribution within the stratum: both columns are permutations of the
        # identical quantile grid; missing curvature falls back to the stratum median value
        if valid.any():
            median = float(np.median(curv[valid]))
            curv_filled = np.where(valid, curv, median)
        else:
            curv_filled = np.zeros(len(members))
        cooc = count[members].astype(float)
        w_curv[members] = 0.5 + _quantile_ranks(curv_filled)
        w_cooc[members] = 0.5 + _quantile_ranks(cooc)
    print("strata", len(strata), "missing curvature pairs", missing_curv,
          "mean w_curv", float(w_curv.mean()), "mean w_cooc", float(w_cooc.mean()))
    order = np.lexsort((pairs[:, 1], pairs[:, 0]))
    pairs = pairs[order]
    keys_pair = pairs[:, 0].astype(np.int64) * N_ITEMS + pairs[:, 1].astype(np.int64)
    np.savez_compressed(
        OUT / "AUX_TABLE_312.npz",
        pair_keys=keys_pair.astype(np.int64),
        l1=b_l1[pairs[:, 1]].astype(np.int64),
        l2=b_l2[pairs[:, 1]].astype(np.int64),
        w_curv=w_curv[order], w_cooc=w_cooc[order], stratum=stratum_id[order],
        legal=legal)
    summary = {
        "schema": "genrec.issue312.aux/1",
        "reference_sid": str(B_SID.relative_to(REPO)),
        "reference_sid_sha256": __import__("hashlib").sha256(B_SID.read_bytes()).hexdigest(),
        "pairs": int(len(pairs)),
        "strata": len(strata),
        "missing_curvature_pairs": missing_curv,
        "mean_w_curv": float(w_curv.mean()),
        "mean_w_cooc": float(w_cooc.mean()),
        "legal_l1": int((legal_counts > 0).sum()),
        "legal_mean_l2_per_l1": float(legal_counts[legal_counts > 0].mean()),
    }
    (OUT / "AUX_TABLE_312.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
