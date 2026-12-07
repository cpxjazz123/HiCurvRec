"""Issue #899 / CLAUDE 63: layered SID metrics for the completed HypRQ Stage2 run.

Definitions are the ones documented in the issue354 hand-recompute scripts:
l1_hard_er is the participation ratio; prefixes are exact code tuples; the
positive/negative prefix hit rates use the next-item pairs from train.parquet.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
ARM = "TIGER_2018_hyprq_rq"
RUN = "stage2_820b5311141f43b0a370521b519c1781"
N = 9922
SEED = 42
SID_PATH = (REPO / "results/stage2_RQ-VAE/_runs" / RUN / ARM / "result/item_sids.json")
TRAIN = REPO / "results/stage0_build_parquet_2018/train.parquet"
VALID = REPO / "results/stage0_build_parquet_2018/valid.parquet"
OUT = REPO / "results/research/issue899/stage2_metrics.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def entropy_bits(counts: np.ndarray) -> float:
    p = counts / counts.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def main() -> None:
    train = pq.read_table(TRAIN, columns=["seen_history", "target"]).to_pylist()
    pairs = np.asarray([(int(r["seen_history"][-1]), int(r["target"])) for r in train
                        if r["seen_history"] and r["target"] is not None], dtype=np.int64)
    rng = np.random.default_rng(SEED)
    observed = {}
    for a, t in pairs:
        observed.setdefault(int(a), set()).add(int(t))

    payload = json.loads(SID_PATH.read_text(encoding="utf-8"))
    sid = np.asarray([[int(payload[str(i)][j]) for j in range(4)]
                      for i in range(N)], dtype=np.int64)
    l1, l2, l3 = sid[:, 0], sid[:, 1], sid[:, 2]
    c1 = np.bincount(l1, minlength=256).astype(np.float64)
    c2 = Counter(zip(l1.tolist(), l2.tolist()))
    c3 = Counter(zip(l1.tolist(), l2.tolist(), l3.tolist()))
    c4 = Counter(map(tuple, sid.tolist()))
    prefix_group = np.asarray([c2[(int(a), int(b))] for a, b in zip(l1, l2)], dtype=np.float64)
    joint = Counter(zip(l1.tolist(), l2.tolist(), l3.tolist()))
    p2 = Counter(zip(l1.tolist(), l2.tolist()))
    total = sum(p2.values())
    h_cond = 0.0
    for (a, b), n_ab in p2.items():
        within = np.asarray([cnt for (a2, b2, _), cnt in joint.items()
                             if a2 == a and b2 == b], dtype=np.float64) / n_ab
        h_cond += (n_ab / total) * float(-(within * np.log2(within)).sum())

    anchor = l1[pairs[:, 0]]
    target = l1[pairs[:, 1]]
    pos_hit = float((anchor == target).mean())
    negatives = rng.integers(0, N, size=len(pairs)).astype(np.int64)
    for i, (a, _t) in enumerate(pairs):
        observed_items = observed.get(int(a), set())
        for _ in range(100):
            if int(negatives[i]) not in observed_items and int(negatives[i]) != int(a):
                break
            negatives[i] = int(rng.integers(0, N))
    neg_hit = float((anchor == l1[negatives]).mean())

    record = {
        "schema": "genrec.sid_layers/1",
        "arm": ARM,
        "run_id": RUN,
        "sid": {"path": str(SID_PATH), "sha256": sha(SID_PATH)},
        "stage2_run_id": RUN,
        "sid_path": str(SID_PATH),
        "sid_sha256": sha(SID_PATH),
        "train_input": str(TRAIN),
        "train_input_sha256": sha(TRAIN),
        "valid_input": str(VALID),
        "valid_input_sha256": sha(VALID),
        "candidate": {
            "tree": "stage2_RQ-VAE/reproduce/TIGER_2018_hyprq_rq",
            "commit": "38e66a6cde4bad34d46376822cf2da73f08f9e73",
            "source_digest": "eaad196f0478cb3c8f70a310c658ea4dd6d77ff854ea46d348ac43065d802bac",
            "config_sha256": "1fe4e379f07aa843d15be75e16cac39df775e36d3bcd4947360f65dcfef70a1d",
        },
        "items": N,
        "pairs": int(len(pairs)),
        "l1_hard_er": float((c1.sum() ** 2) / (c1 ** 2).sum()),
        "l1_distinct": int(len(c1.nonzero()[0])),
        "distinct_l2_prefixes": int(len(c2)),
        "distinct_trigrams": int(len(c3)),
        "distinct_full": int(len(c4)),
        "l3_collision": float(1.0 - len(c3) / N),
        "l4_collision": float(1.0 - len(c4) / N),
        "l1_pos_prefix_hit": pos_hit,
        "l1_neg_prefix_hit": neg_hit,
        "l3_refinement_gain_bits": float(np.log2(prefix_group).mean()),
        "conditional_g3_bits": h_cond,
        "conditional_prefix_survival_difference": pos_hit - neg_hit,
        "entropy_bits": {"l1": entropy_bits(c1), "l2": entropy_bits(
            np.asarray(list(c2.values()), dtype=np.float64)),
            "l3": entropy_bits(np.asarray(list(c3.values()), dtype=np.float64))},
    }
    target_path = (REPO / "results/stage2_RQ-VAE" / ARM / "stage2_metrics"
                   / (record["sid_sha256"] + ".json"))
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(json.dumps(record, indent=1), encoding="utf-8")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps({key: record[key] for key in
                      ("sid_sha256", "l1_hard_er", "l3_collision", "l3_refinement_gain_bits",
                       "conditional_g3_bits", "l1_pos_prefix_hit", "l1_neg_prefix_hit")},
                     indent=2))
    print("written", target_path)


if __name__ == "__main__":
    main()
