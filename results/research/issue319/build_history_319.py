"""Issue #319: the pooled full-history table for the aux head (cap 20, last items)."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path("/fs04/ar57/wenyu/GeneRec")
OUT = Path(__file__).resolve().parent
REFERENCE_SID = REPO / "results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq/result/item_sids.json"
N_ITEMS = 9922
CAP = 20
SEED = 42


def main() -> int:
    raw = json.loads(REFERENCE_SID.read_text())
    l1 = np.array([raw[str(i)][0] for i in range(N_ITEMS)], dtype=np.int64)
    l2 = np.array([raw[str(i)][1] for i in range(N_ITEMS)], dtype=np.int64)
    frame = pq.read_table(REPO / "results/stage0_build_parquet_2018/train.parquet",
                          columns=["user", "history", "seen_history", "target"]).to_pylist()
    rows = []
    for row in frame:
        history = row["history"]
        if history is None or len(history) == 0 or row["target"] is None:
            continue
        seen = row["seen_history"]
        rows.append({"user": int(row["user"]),
                     "history": [int(x) for x in history[-CAP:]],
                     "anchor": int(seen[-1]) if seen else int(history[-1]),
                     "seen_anchor": int(seen[-1]) if seen else int(history[-1]),
                     "target": int(row["target"]),
                     "length": int(len(history))})
    anchor_match = float(np.mean([r["anchor"] == r["seen_anchor"] for r in rows]))
    strata = defaultdict(list)
    for index, row in enumerate(rows):
        strata[(int(l1[row["target"]]), row["length"])].append(index)
    rng = np.random.default_rng(SEED)
    donor_index = np.full(len(rows), -1, dtype=np.int64)
    for key, members in strata.items():
        members = np.array(members)
        if len(members) < 2:
            continue
        users = np.array([rows[m]["user"] for m in members])
        l2s = np.array([l2[rows[m]["target"]] for m in members])
        for index in members:
            options = members[(users != rows[index]["user"]) & (l2s != l2[rows[index]["target"]])]
            if len(options):
                donor_index[index] = int(options[rng.integers(0, len(options))])
    keys, hist_ids, hist_mask, donor_ids, donor_mask = [], [], [], [], []
    matched = 0
    for index, row in enumerate(rows):
        key = row["anchor"] * N_ITEMS + row["target"]
        ids = np.zeros(CAP, dtype=np.int64)
        mask = np.zeros(CAP, dtype=np.int64)
        ids[:len(row["history"])] = row["history"]
        mask[:len(row["history"])] = 1
        keys.append(key); hist_ids.append(ids); hist_mask.append(mask)
        if donor_index[index] >= 0:
            d = rows[donor_index[index]]
            dids = np.zeros(CAP, dtype=np.int64)
            dmask = np.zeros(CAP, dtype=np.int64)
            dids[:len(d["history"])] = d["history"]
            dmask[:len(d["history"])] = 1
            donor_ids.append(dids); donor_mask.append(dmask)
            matched += 1
        else:
            donor_ids.append(ids); donor_mask.append(mask)
    order = np.argsort(np.array(keys), kind="stable")
    np.savez_compressed(OUT / "HISTORY_319.npz",
                        pair_keys=np.array(keys, dtype=np.int64)[order],
                        history_ids=np.array(hist_ids, dtype=np.int64)[order],
                        history_mask=np.array(hist_mask, dtype=np.int64)[order],
                        donor_history=np.array(donor_ids, dtype=np.int64)[order],
                        donor_mask=np.array(donor_mask, dtype=np.int64)[order])
    summary = {"schema": "genrec.issue319.history/1", "cap": CAP, "seed": SEED,
               "rows": len(keys), "matched_donors": matched,
               "anchor_matches_seen_anchor": anchor_match,
               "reference_sid_sha256": __import__("hashlib").sha256(REFERENCE_SID.read_bytes()).hexdigest()}
    (OUT / "HISTORY_319.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
