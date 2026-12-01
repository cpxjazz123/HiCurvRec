"""Independent re-derivation of the R2-123 L1/L2 dropout diagnosis from archived predictions.

Reads only frozen artifacts:
  results/stage3_T5Train/TIGER_2018_beh_rq/logs/Amazon_2018_Instruments/Nov-29-2026_19-23-18
  results/stage0_build_parquet_2018/{test,train}.parquet
No training, no SID re-export.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
RUN = REPO / "results/stage3_T5Train/TIGER_2018_beh_rq/logs/Amazon_2018_Instruments/Nov-29-2026_19-23-18"
PRED = RUN / "predictions/rank0.jsonl"
OUT = Path(__file__).resolve().parent / "diagnose_123.json"


def main() -> None:
    test = pd.read_parquet(REPO / "results/stage0_build_parquet_2018/test.parquet")
    train = pd.read_parquet(REPO / "results/stage0_build_parquet_2018/train.parquet")
    # Transition graph from the frozen training rule (longest history per user + target).
    longest = train.loc[train.assign(hlen=train["seen_history"].map(len)).groupby("user")["hlen"].idxmax()]
    neighbours: dict[int, set[int]] = defaultdict(set)
    for history, target in zip(longest["seen_history"].to_numpy(), longest["target"].to_numpy()):
        seq = [int(x) for x in history] + [int(target)]
        for a, b in zip(seq[:-1], seq[1:]):
            if a == b:
                continue
            neighbours[a].add(b)
            neighbours[b].add(a)
    two_hop = {u: set(v) for u, v in neighbours.items()}
    for u in list(two_hop):
        ring: set[int] = set()
        for v in two_hop[u]:
            ring |= neighbours.get(v, set())
        two_hop[u] = ring - {u} - two_hop[u]

    rows = [json.loads(line) for line in PRED.open(encoding="utf-8")]
    if len(rows) != len(test):
        raise SystemExit("prediction rows %d != test rows %d" % (len(rows), len(test)))
    last_hist = np.asarray([int(h[-1]) if len(h) else -1 for h in test["seen_history"].to_numpy()])
    target = test["target"].to_numpy(dtype=np.int64)

    l1_drop = l1_keep = direct_drop = hop2_drop = direct_keep = hop2_keep = 0
    n_direct = n_hop2 = 0
    full_hits = 0
    l2_drop_after_l1 = l2_cond = l3_drop_after_l2 = l3_cond = 0
    for row, anchor, tgt in zip(rows, last_hist, target):
        target_sid = row["target_sid"]
        top = [c for c in row["topk"] if c.get("sid_generated")]
        l1_hit = any(c["sid_generated"][0] == target_sid[0] for c in top)
        l2_hit = any(c["sid_generated"][:2] == target_sid[:2] for c in top)
        full = any(c["item"] == int(tgt) for c in top)
        full_hits += int(full)
        if l1_hit:
            if l2_hit:
                l2_cond += 1
            else:
                l2_drop_after_l1 += 1
        if l1_hit and l2_hit:
            l3_cond += 1
        direct = int(tgt) in neighbours.get(int(anchor), set())
        hop2 = int(tgt) in two_hop.get(int(anchor), set())
        n_direct += int(direct)
        n_hop2 += int(hop2)
        if l1_hit:
            l1_keep += 1
            direct_keep += int(direct)
            hop2_keep += int(hop2)
        else:
            l1_drop += 1
            direct_drop += int(direct)
            hop2_drop += int(hop2)


    payload = {
        "run": str(RUN.relative_to(REPO)),
        "rows": len(rows),
        "l1_in_beam": l1_keep,
        "l1_dropped": l1_drop,
        "direct_edge_rows": n_direct,
        "two_hop_only_or_more_rows": n_hop2,
        "l1_dropped_with_direct_edge": direct_drop,
        "l1_dropped_with_two_hop_path": hop2_drop,
        "l1_kept_with_direct_edge": direct_keep,
        "l1_kept_with_two_hop_path": hop2_keep,
        "full_sid_in_final_top10": full_hits,
        "recall_at_10": full_hits / len(rows),
        "l1_in_final10_then_l2_dropped": l2_drop_after_l1,
        "l1_in_final10_then_l2_kept": l2_cond,
        "l1_l2_in_final10_then_l3_kept": l3_cond,
    }
    OUT.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(json.dumps(payload, indent=1))


if __name__ == "__main__":
    main()
