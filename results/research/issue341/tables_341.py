"""Issue #341 C3: reconstruct the frozen training sample tables read-only and match them to the
test pairs.

The #340 tables were built by one rng-ordered procedure (build_340.py, seed 42). This script
replays that procedure without writing the tables, checks the reconstruction against the stored
arrays byte-for-byte (np.array_equal), recovers per-row the mining target and the selected flags,
and reports the ID / fallback / coverage statistics and the exact / anchor-only / prefix-level
matching against the 24,772 test pairs. Nothing here writes back into the training tables.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from tools.graph_infra.behavior_graph_2018 import load as load_graph  # noqa: E402

K_HARD = 2
SHARE = 0.5
SEED = 42
REF_SID = REPO / "results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq/result/item_sids.json"
BASE_TABLE = REPO / "results/research/issue330/branch_table330.npz"
TABLES = {
    "hardT": REPO / "results/research/issue340/branch_table340_cand.npz",
    "hardC": REPO / "results/research/issue340/branch_table340_ctrl.npz",
}
N_ITEMS = 9922


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    rng = np.random.default_rng(SEED)
    sid = json.loads(REF_SID.read_text())
    l1 = np.array([int(sid[str(i)][0]) for i in range(N_ITEMS)])
    l2 = np.array([int(sid[str(i)][1]) for i in range(N_ITEMS)])
    graph = load_graph()
    fwd = graph.forward.tocsr(); und = graph.undirected.tocsr()
    train = pq.read_table(REPO / "results/stage0_build_parquet_2018/train.parquet",
                          columns=["seen_history", "target"]).to_pylist()
    pairs = np.asarray([(int(r["seen_history"][-1]), int(r["target"])) for r in train
                        if r["seen_history"] and r["target"] is not None], dtype=np.int64)
    seen = {}
    for a, t in pairs:
        seen.setdefault(int(a), set()).add(int(t))
    direct = np.asarray(fwd[pairs[:, 0], pairs[:, 1]]).ravel() > 0
    tri = (und @ und).tocsr()
    triangle = np.asarray(tri[pairs[:, 0], pairs[:, 1]]).ravel() > 0
    closed = direct & triangle
    base = np.load(BASE_TABLE)
    anchors = base["anchors"].astype(np.int64)
    pos_curv = base["pos_curv"].astype(np.int64)
    base_neg = base["negatives"].astype(np.int64)
    pos_targets = {}
    for a, t in pairs:
        pos_targets.setdefault(int(a), set()).add(int(t))
    anchor_closed = np.zeros(len(anchors), dtype=bool)
    anchor_open = np.zeros(len(anchors), dtype=bool)
    for i, a in enumerate(anchors):
        targets = pos_targets.get(int(a), set())
        is_closed = any((int(fwd[a, t]) > 0) and (int(tri[a, t]) > 0) for t in targets)
        anchor_closed[i] = is_closed
        anchor_open[i] = bool(targets) and not is_closed
    closed_idx = np.flatnonzero(anchor_closed)
    open_idx = np.flatnonzero(anchor_open)
    n_take = int(round(min(len(closed_idx), len(open_idx)) * SHARE))
    cand_idx = rng.choice(closed_idx, size=n_take, replace=False)
    ctrl_idx = rng.choice(open_idx, size=n_take, replace=False)

    by_l1 = {v: np.flatnonzero(l1 == v) for v in np.unique(l1)}
    by_l1_l2 = {(int(a_), int(b_)): np.flatnonzero((l1 == a_) & (l2 == b_))
                for a_, b_ in zip(l1, l2)}
    rev = fwd.T.tocsr()
    direct_cols = {}
    for a_ in range(N_ITEMS):
        direct_cols[a_] = set(fwd[a_].indices) | set(rev[a_].indices)

    def pool_for(anchor: int, target: int) -> np.ndarray:
        same_l1 = by_l1[int(l1[target])]
        same_l2 = by_l1_l2[(int(l1[target]), int(l2[target]))]
        cand = np.setdiff1d(same_l1, same_l2, assume_unique=True)
        drop = seen.get(anchor, set()) | {anchor}
        mask = np.ones(len(cand), dtype=bool)
        for pos, item in enumerate(cand):
            if int(item) in drop or int(item) in direct_cols[anchor]:
                mask[pos] = False
        return cand[mask]

    def hard_for(anchor: int, target: int):
        pool = pool_for(anchor, target)
        if len(pool) == 0:
            return None
        return rng.choice(pool, size=min(K_HARD, len(pool)), replace=False)

    mining_target = np.full(len(anchors), -1, dtype=np.int64)

    def fill(idx):
        hard = np.full((len(anchors), K_HARD), -1, dtype=np.int64)
        filled = 0
        for i in idx:
            a = int(anchors[i])
            targets = sorted(pos_targets.get(a, ()))
            if not targets:
                continue
            got = None
            chosen_t = -1
            for t in targets:
                got = hard_for(a, t)
                if got is not None:
                    chosen_t = t
                    break
            if got is None:
                continue
            hard[i, :len(got)] = got
            mining_target[i] = chosen_t
            filled += 1
        for i in range(len(anchors)):
            if hard[i, 0] >= 0:
                continue
            pool = [int(x) for x in base_neg[i] if x >= 0]
            if not pool:
                continue
            pick = rng.choice(pool, size=min(K_HARD, len(pool)), replace=False)
            hard[i, :len(pick)] = pick
        return hard, filled

    cand_hard, cand_filled = fill(cand_idx)
    ctrl_hard, ctrl_filled = fill(ctrl_idx)
    del mining_target  # the second fill shares the same deterministic mining targets
    # mining targets are target-independent of the arm; recompute them deterministically
    mining = np.full(len(anchors), -1, dtype=np.int64)
    for i in range(len(anchors)):
        a = int(anchors[i])
        targets = sorted(pos_targets.get(a, ()))
        for t in targets:
            if len(pool_for(a, t)) > 0:
                mining[i] = t
                break

    sel = {"hardT": (cand_idx, cand_filled), "hardC": (ctrl_idx, ctrl_filled)}
    rebuilt = {"hardT": cand_hard, "hardC": ctrl_hard}
    report = {"schema": "genrec.issue341.tables/1", "rows": int(len(anchors)),
              "selected": {"hardT": int(cand_filled), "hardC": int(ctrl_filled)},
              "arms": {}}
    for arm, path in TABLES.items():
        stored = np.load(path)
        eq = bool(np.array_equal(stored["hard"], rebuilt[arm]))
        assert eq, "the reconstruction does not reproduce %s" % arm
        idx, filled = sel[arm]
        hard = stored["hard"].astype(np.int64)
        valid = hard >= 0
        entry = {
            "path": str(path.relative_to(REPO)), "sha256": sha(path),
            "hard_sha256_reconstructed": hashlib.sha256(rebuilt[arm].tobytes()).hexdigest(),
            "reconstruction_equal": eq,
            "selected": int(filled), "selected_expected": 1191,
            "rows_with_both_slots": int((valid.sum(axis=1) == 2).sum()),
            "rows_with_one_slot": int((valid.sum(axis=1) == 1).sum()),
            "rows_with_no_slot": int((valid.sum(axis=1) == 0).sum()),
            "ids_out_of_range": int(((hard[valid] < 0) | (hard[valid] >= N_ITEMS)).sum()),
            "duplicate_within_hard": int(sum(
                hard[i, 0] == hard[i, 1] for i in range(len(hard)) if hard[i, 1] >= 0)),
            "hard_in_negatives": int(sum(
                (hard[i, j] >= 0) and (hard[i, j] in set(base_neg[i].tolist()))
                for i in range(len(hard)) for j in range(K_HARD))),
            "mining_target_positive_in_curv": int(sum(
                (mining[i] >= 0) and (mining[i] in set(pos_curv[i].tolist()))
                for i in range(len(mining)))),
            "mining_target_valid": int((mining >= 0).sum()),
        }
        # per-selected-row: the hard items' L1 equals the mining target's L1 (by construction)
        same_l1 = 0
        for i in idx:
            t = int(mining[i]) if mining[i] >= 0 else -1
            if t < 0:
                continue
            if all(int(l1[x]) == int(l1[t]) and int(l2[x]) != int(l2[t])
                   for x in hard[i] if x >= 0):
                same_l1 += 1
        entry["selected_hard_same_l1_diff_l2"] = same_l1
        report["arms"][arm] = entry
    # the test pair matching
    test = pq.read_table(REPO / "results/stage0_build_parquet_2018/test.parquet",
                         columns=["user", "seen_history", "target"]).to_pylist()
    t_anchor = np.array([int(r["seen_history"][-1]) for r in test], dtype=np.int64)
    t_target = np.array([int(r["target"]) for r in test], dtype=np.int64)
    t_user = np.array([int(r["user"]) for r in test], dtype=np.int64)
    table_index = {int(a): i for i, a in enumerate(anchors)}
    exact = np.zeros(len(test), dtype=bool)
    anchor_only = np.zeros(len(test), dtype=bool)
    row_of = np.full(len(test), -1, dtype=np.int64)
    for j, (a, t) in enumerate(zip(t_anchor, t_target)):
        i = table_index.get(int(a), -1)
        if i < 0:
            continue
        row_of[j] = i
        if int(mining[i]) == int(t):
            exact[j] = True
        else:
            anchor_only[j] = True
    # prefix-level: the target L1 (reference SID) has at least one hard negative with that L1
    hard_l1 = {arm: set(int(l1[x]) for x in rebuilt[arm].ravel() if x >= 0) for arm in TABLES}
    prefix_cover = {arm: np.array([int(l1[t]) in hard_l1[arm] for t in t_target], dtype=bool)
                    for arm in TABLES}
    matched = exact | anchor_only
    report["test_matching"] = {
        "rows": int(len(test)),
        "exact": int(exact.sum()),
        "anchor_only": int(anchor_only.sum()),
        "matched_either": int(matched.sum()),
        "window_positives": int((row_of >= 0).sum()),
        "prefix_cover": {arm: int(prefix_cover[arm].sum()) for arm in TABLES},
        "prefix_cover_denominator": int(len(test)),
        "unmatched": int((~matched & ~prefix_cover["hardT"]).sum()),
        "anchor_share_of_exact": float(exact.sum() / max(1, len(test))),
    }
    np.savez_compressed(OUT / "TABLE_MATCH_341.npz",
                        row_of=row_of, exact=exact, anchor_only=anchor_only,
                        mining=mining, anchor_closed=anchor_closed, anchor_open=anchor_open,
                        cand_index=np.sort(cand_idx), ctrl_index=np.sort(ctrl_idx),
                        t_anchor=t_anchor, t_target=t_target, t_user=t_user,
                        prefix_cover_hardT=prefix_cover["hardT"],
                        prefix_cover_hardC=prefix_cover["hardC"])
    (OUT / "TABLES_341.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
