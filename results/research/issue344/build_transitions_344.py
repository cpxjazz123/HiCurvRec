"""Issue #344: freeze the directed adjacent-event counts, the denominator, and the held-out pairs."""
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
N_ITEMS = 9922
TOP_K_DENOM = 512
SEED = 42
HELD_OUT_USERS = 0.10


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    frame = pq.read_table(REPO / "results/stage0_build_parquet_2018/train.parquet",
                          columns=["user", "history", "target"]).to_pylist()
    rng = np.random.default_rng(SEED)
    users = sorted({str(r["user"]) for r in frame})
    held = set(rng.choice(users, size=max(1, int(round(len(users) * HELD_OUT_USERS))),
                          replace=False).tolist())
    counts: Counter = Counter()
    held_pairs: list[tuple[int, int]] = []
    n_pairs = 0
    for r in frame:
        hist = [int(x) for x in (r["history"] or [])]
        tgt = int(r["target"])
        seq_pairs = list(zip(hist[:-1], hist[1:])) + ([(hist[-1], tgt)] if hist else [])
        if str(r["user"]) in held:
            held_pairs.extend(seq_pairs)
            continue
        for a, y in seq_pairs:
            if a == y:
                continue
            counts[(a, y)] += 1
            n_pairs += 1
    in_deg = np.zeros(N_ITEMS, dtype=np.int64)
    for (_a, y), c in counts.items():
        in_deg[y] += c
    denom = np.argsort(-in_deg, kind="stable")[:TOP_K_DENOM].astype(np.int64)
    # the per-anchor successor arrays
    anchors = np.array(sorted({a for a, _y in counts}), dtype=np.int64)
    succ = {int(a): [] for a in anchors}
    for (a, y), c in counts.items():
        succ[int(a)].append((int(y), int(c)))
    succ_flat = np.array([y for a in anchors for y, _c in sorted(succ[int(a)])], dtype=np.int64)
    cnt_flat = np.array([c for a in anchors for _y, c in sorted(succ[int(a)])], dtype=np.int64)
    offsets = np.zeros(len(anchors) + 1, dtype=np.int64)
    for i, a in enumerate(anchors):
        offsets[i + 1] = offsets[i] + len(succ[int(a)])
    hp = np.array([p for p in held_pairs if p[0] != p[1]], dtype=np.int64)
    rng2 = np.random.default_rng(SEED + 1)
    if len(hp) > 20000:
        hp = hp[rng2.choice(len(hp), size=20000, replace=False)]
    stats = {"schema": "genrec.issue344.transitions/1",
             "train_rows": len(frame), "held_out_users": len(held),
             "train_pairs": int(n_pairs), "distinct_pairs": int(len(counts)),
             "anchors": int(len(anchors)), "heldout_pairs": int(len(hp)),
             "denominator_items": int(len(denom)),
             "count_sum": int(sum(counts.values())),
             "max_count": int(max(counts.values())),
             "train_input_sha256": sha(REPO / "results/stage0_build_parquet_2018/train.parquet"),
             "anchor_degree_mean": float(np.diff(offsets).mean())}
    np.savez_compressed(OUT / "transitions_344.npz",
                        anchors=anchors, succ_flat=succ_flat, cnt_flat=cnt_flat,
                        offsets=offsets, denom=denom, heldout=hp, in_deg=in_deg)
    (OUT / "TRANSITIONS_344.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
