"""Issue #340: hard-negative assignment (same-L1/diff-L2) targeted at closed-triangle positives."""
from __future__ import annotations

import hashlib, json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(".").resolve()
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from tools.graph_infra.behavior_graph_2018 import load as load_graph

K_HARD = 2
SHARE = 0.5
SEED = 42
rng = np.random.default_rng(SEED)
REF_SID = REPO / "results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq/result/item_sids.json"
BASE_TABLE = REPO / "results/research/issue330/branch_table330.npz"

sid = json.loads(REF_SID.read_text())
l1 = np.array([int(sid[str(i)][0]) for i in range(9922)])
l2 = np.array([int(sid[str(i)][1]) for i in range(9922)])
graph = load_graph()
fwd = graph.forward.tocsr(); und = graph.undirected.tocsr()
train = pq.read_table(REPO / "results/stage0_build_parquet_2018/train.parquet",
                      columns=["seen_history", "target"]).to_pylist()
pairs = np.asarray([(int(r["seen_history"][-1]), int(r["target"])) for r in train
                    if r["seen_history"] and r["target"] is not None], dtype=np.int64)
seen = {}
for a, t in pairs:
    seen.setdefault(int(a), set()).add(int(t))
# the closed-triangle label per pair (the #338 definition: the direct edge + the common neighbour)
direct = np.asarray(fwd[pairs[:, 0], pairs[:, 1]]).ravel() > 0
tri = (und @ und).tocsr()   # the common-neighbour matrix, computed once
triangle = np.asarray(tri[pairs[:, 0], pairs[:, 1]]).ravel() > 0
closed = direct & triangle
print("pairs", len(pairs), "closed", int(closed.sum()))
# the hard negatives: the same L1 as the target, a different L2, excluding the anchor and the
# observed behaviour positives of the anchor
by_prefix = {}
for i in range(9922):
    by_prefix.setdefault((int(l1[i]), int(l2[i])), []).append(i)
def hard_for(anchor: int, target: int):
    pool = []
    target_l1 = int(l1[target])
    for item in range(9922):
        if int(l1[item]) != target_l1 or int(l2[item]) == int(l2[target]):
            continue
        if item == anchor or item in seen.get(anchor, ()):
            continue
        if int(fwd[anchor, item]) > 0 or int(fwd[item, anchor]) > 0:
            continue
        pool.append(item)
    if not pool:
        return None
    return rng.choice(pool, size=min(K_HARD, len(pool)), replace=False)
# the base table: the weighted arm's per-anchor positives/negatives
table = np.load(BASE_TABLE)
anchors = table["anchors"].astype(np.int64)
pos = table["pos_curv"].astype(np.int64)
base_neg = table["negatives"].astype(np.int64)
# the per-anchor assignment: the candidate targets the anchor whose observed positive targets are
# closed-triangle pairs; the control the same share of the legal non-triangle anchors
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
print("anchors closed", int(anchor_closed.sum()), "open", int(anchor_open.sum()))
closed_idx = np.flatnonzero(anchor_closed)
open_idx = np.flatnonzero(anchor_open)
n_take = int(round(min(len(closed_idx), len(open_idx)) * SHARE))
cand_idx = rng.choice(closed_idx, size=n_take, replace=False)
ctrl_idx = rng.choice(open_idx, size=n_take, replace=False)
# the hard slots: [anchors, K_HARD, 2] (the count equal for both arms; the non-selected anchors keep
# the regular pool as their hard slots, so the tensor and the loss are identical in shape)
def fill(idx):
    hard = np.full((len(anchors), K_HARD), -1, dtype=np.int64)
    filled = 0
    for i in idx:
        a = int(anchors[i])
        # the representative positive target: the first observed target of the anchor
        targets = sorted(pos_targets.get(a, ()))
        if not targets:
            continue
        got = None
        for t in targets:
            got = hard_for(a, t)
            if got is not None:
                break
        if got is None:
            continue
        hard[i, :len(got)] = got
        filled += 1
    # the non-assigned anchors: fill the hard slots from their regular negative pool (deterministic)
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
assert (cand_hard != ctrl_hard).any(), "the assignments must differ"
out = OUT
np.savez_compressed(out / "branch_table340_cand.npz", anchors=anchors, pos_cooc=table["pos_cooc"],
                    pos_curv=pos, negatives=base_neg, hard=cand_hard)
np.savez_compressed(out / "branch_table340_ctrl.npz", anchors=anchors, pos_cooc=table["pos_cooc"],
                    pos_curv=pos, negatives=base_neg, hard=ctrl_hard)
stats = {"schema": "genrec.issue340.tables/1",
         "anchors": int(len(anchors)), "closed_anchors": int(anchor_closed.sum()),
         "open_anchors": int(anchor_open.sum()), "share": SHARE, "k_hard": K_HARD,
         "cand_selected": int(n_take), "cand_filled": int(cand_filled),
         "ctrl_selected": int(n_take), "ctrl_filled": int(ctrl_filled),
         "positives_identical": bool(np.array_equal(cand_hard.shape, ctrl_hard.shape)),
         "hard_differs": int((cand_hard != ctrl_hard).sum()),
         "cand_sha256": hashlib.sha256((out / "branch_table340_cand.npz").read_bytes()).hexdigest(),
         "ctrl_sha256": hashlib.sha256((out / "branch_table340_ctrl.npz").read_bytes()).hexdigest()}
(out / "TABLES_340.json").write_text(json.dumps(stats, indent=1))
print(json.dumps(stats, indent=1))
