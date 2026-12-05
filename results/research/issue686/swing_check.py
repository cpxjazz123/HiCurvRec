"""Issue #686: full Swing score table on the frozen training split."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_quasid2_rq"
sys.path.insert(0, str(TREE))
import quasid  # noqa: E402


def main() -> int:
    start = time.time()
    frame = pd.read_parquet(REPO / "results/stage0_build_parquet_2018/train.parquet")
    read_s = time.time() - start
    t0 = time.time()
    scores = quasid.swing_scores(frame)
    score_s = time.time() - t0
    users = quasid._interaction_sets(frame)
    item_users: dict[int, set[int]] = {}
    for user, items in users.items():
        for item in items:
            item_users.setdefault(item, set()).add(user)
    pairs = np.asarray([(i, j) for _, i, j in scores], dtype=np.int64)
    # The trainer's deterministic draw for epoch 0.
    rng = np.random.default_rng(quasid.PAIR_BATCH * 0 + 42)
    sel = rng.choice(len(pairs), size=min(quasid.PAIR_BATCH, len(pairs)), replace=False)
    sampled = pairs[sel]
    sampled_ok = all((int(i), int(j)) in {(int(a), int(b)) for _, a, b in scores}
                     for i, j in sampled)
    # Old path: ordered prefixes from seen_history, no user identity.
    old = set()
    for history in frame["seen_history"].to_numpy():
        if history is None or len(history) < 2:
            continue
        items = [int(x) for x in history]
        for a in range(len(items)):
            for b in range(a + 1, len(items)):
                old.add((items[a], items[b]))
    old_only = old - {(int(i), int(j)) for i, j in pairs}
    new_only = {(int(i), int(j)) for i, j in pairs} - old
    record = {
        "schema": "genrec.issue686.swing/1",
        "train_rows": int(len(frame)),
        "users": int(len(users)),
        "items": int(len(item_users)),
        "positive_support_pairs": int(len(pairs)),
        "score_seconds": round(score_s, 2),
        "read_seconds": round(read_s, 2),
        "users_mean_items": round(float(np.mean([len(v) for v in users.values()])), 4),
        "users_max_items": int(max(len(v) for v in users.values())),
        "top_pairs": [{"score": round(float(s), 12), "trigger": int(i), "target": int(j)}
                      for s, i, j in scores[:10]],
        "sampling": {"budget": int(quasid.PAIR_BATCH), "selected": int(len(sampled)),
                     "all_selected_in_scores": bool(sampled_ok)},
        "old_ordered_pairs": int(len(old)),
        "old_only_pairs": int(len(old_only)),
        "new_only_pairs": int(len(new_only)),
        "score_min": float(scores[-1][0]) if scores else None,
        "score_max": float(scores[0][0]) if scores else None,
    }
    out = Path(__file__).resolve().parent / "swing_scores.json"
    out.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=1)[:2500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
