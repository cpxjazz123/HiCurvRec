"""Issue #342 / CLAUDE 63: the layered SID metrics record for the two arms (hand recompute).

Definitions (documented, recomputed from the exported SID only; the historical script is gone):
  l1_effective_codes    participation ratio (sum p)^2 / sum p^2 of the level-1 code distribution
  l1_train_hard_er      train-pair positive/negative L1 prefix hit ratio (pos_share/neg_share);None when not computable
  distinct_l1/l2_prefixes / distinct_trigrams / distinct_full   the distinct code counts
  l3_collision          (items - distinct_trigrams) / items; l4_collision similar over the full code
  l1_pos_prefix_hit     fraction of train (anchor, target) pairs with equal level-1 codes
  l1_neg_prefix_hit     fraction of the same count of deterministic non-observed items sharing the
                        anchor's level-1 code (seed 42)
  l3_refinement_gain_bits   mean over items of log2(size of the item's (L1,L2) group) -- the bits the
                        third level restores on top of the prefix
  conditional_g3_bits   H(L3 | L1, L2) of the code distribution
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
ARMS = {
    "TIGER_2018_r3b_rq": "stage2_9d318687ffc04dba8d34cebd57236df5",
}
N = 9922
SEED = 42


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def hard_er(pos_hit: float, neg_hit: float):
    """The train-pair ER = pos_share/neg_share (the only shared implementation).

    A zero positive share is a legal 0.0 ratio; only a missing/zero/out-of-range
    negative denominator (or a non-finite input) is not computable.
    """
    if not np.isfinite(pos_hit) or not np.isfinite(neg_hit):
        return None, "not computable: non-finite hit share"
    if pos_hit < 0 or pos_hit > 1 or neg_hit < 0 or neg_hit > 1:
        return None, "not computable: hit share out of range"
    if neg_hit == 0:
        return None, "not computable: zero negative denominator"
    return float(pos_hit / neg_hit), None


def entropy_bits(counts: np.ndarray) -> float:
    p = counts / counts.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def main() -> int:
    train = pq.read_table(REPO / "results/stage0_build_parquet_2018/train.parquet",
                          columns=["seen_history", "target"]).to_pylist()
    pairs = np.asarray([(int(r["seen_history"][-1]), int(r["target"])) for r in train
                        if r["seen_history"] and r["target"] is not None], dtype=np.int64)
    rng = np.random.default_rng(SEED)
    observed = {}
    for a, t in pairs:
        observed.setdefault(int(a), set()).add(int(t))
    out = {"schema": "genrec.issue354.stage2_metrics/1", "arms": {}}
    for arm, run in ARMS.items():
        sid_path = (REPO / "results/stage2_RQ-VAE/_runs" / run / arm / "result/item_sids.json").resolve()
        d = json.loads(sid_path.read_text())
        sid = np.array([[int(d[str(i)][j]) for j in range(4)] for i in range(N)], dtype=np.int64)
        l1, l2, l3, l4 = sid[:, 0], sid[:, 1], sid[:, 2], sid[:, 3]
        c1 = np.bincount(l1, minlength=256).astype(np.float64)
        c2 = Counter(zip(l1.tolist(), l2.tolist()))
        c3 = Counter(zip(l1.tolist(), l2.tolist(), l3.tolist()))
        c4 = Counter(map(tuple, sid.tolist()))
        prefix_group = np.array([c2[(int(a), int(b))] for a, b in zip(l1, l2)], dtype=np.float64)
        # the conditional entropy H(L3 | L1, L2)
        joint = Counter(zip(l1.tolist(), l2.tolist(), l3.tolist()))
        p2 = Counter(zip(l1.tolist(), l2.tolist()))
        total = sum(p2.values())
        h_cond = 0.0
        for (a, b), n_ab in p2.items():
            within = {l3v: cnt for (a2, b2, l3v), cnt in joint.items() if a2 == a and b2 == b}
            p = np.array(list(within.values()), dtype=np.float64) / n_ab
            h_cond += (n_ab / total) * float(-(p * np.log2(p)).sum())
        al = l1[pairs[:, 0]]; tl = l1[pairs[:, 1]]
        pos_hit = float((al == tl).mean())
        legal = []
        for a, _t in pairs:
            obs = observed.get(int(a), set())
            choices = [j for j in range(N) if j not in obs and j != int(a)]
            if not choices:
                raise SystemExit(f"no legal negative for item {int(a)}")
            legal.append(int(rng.choice(choices)))
        negs = np.asarray(legal, dtype=np.int64)
        neg_hit = float((al == l1[negs]).mean())
        effective = float((c1.sum() ** 2) / (c1 ** 2).sum())
        hard_er_value, er_note = hard_er(pos_hit, neg_hit)
        rec = {"schema": "genrec.sid_layers/1",
               "arm": arm, "run_id": run,
               "sid": {"path": str(sid_path), "sha256": sha(sid_path)},
               "stage2_run_id": run, "sid_path": str(sid_path),
               "sid_sha256": sha(sid_path),
               "train_input": str(REPO / "results/stage0_build_parquet_2018/train.parquet"),
               "train_input_sha256": sha(REPO / "results/stage0_build_parquet_2018/train.parquet"),
               "items": N, "pairs": int(len(pairs)),
               "l1_effective_codes": effective,
               "l1_train_hard_er": hard_er_value,
               "l1_train_hard_er_note": er_note,
               "supersedes": "pre-fix record where l1_hard_er held the participation ratio (semantic-invalid)",
               "l1_distinct": int(len(c1.nonzero()[0])),
               "distinct_l2_prefixes": int(len(c2)), "distinct_trigrams": int(len(c3)),
               "distinct_full": int(len(c4)),
               "l3_collision": float(1 - len(c3) / N), "l4_collision": float(1 - len(c4) / N),
               "l1_train_pos_prefix_hit": pos_hit, "l1_train_neg_prefix_hit": neg_hit,
               "l3_refinement_gain_bits": float(np.log2(prefix_group).mean()),
               "conditional_g3_bits": h_cond,
               "entropy_bits": {"l1": entropy_bits(c1)}}
        out["arms"][arm] = rec
        target = REPO / "results/stage2_RQ-VAE" / arm / "stage2_metrics" / (rec["sid_sha256"] + ".json")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(rec, indent=1))
        print(json.dumps({k: rec[k] for k in ("arm", "l1_effective_codes", "l1_train_hard_er",
                                              "l3_collision", "l3_refinement_gain_bits",
                                              "conditional_g3_bits", "l1_train_pos_prefix_hit",
                                              "l1_train_neg_prefix_hit")}, indent=1))
        print("written", target)
        tag = f"{arm}_{run[:12]}"
        (OUT / f"STAGE2_METRICS_354_{tag}.json").write_text(
            json.dumps({"schema": out["schema"], "arms": {arm: rec}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
