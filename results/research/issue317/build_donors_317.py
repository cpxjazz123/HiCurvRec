"""Issue #317: the matched-history donor table for the contrastive aux term."""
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
SEED = 42


def build(split: str) -> dict:
    frame = pq.read_table(REPO / f"results/stage0_build_parquet_2018/{split}.parquet",
                          columns=["user", "seen_history", "target"]).to_pylist()
    raw = json.loads(REFERENCE_SID.read_text())
    l1 = np.array([raw[str(i)][0] for i in range(N_ITEMS)], dtype=np.int64)
    l2 = np.array([raw[str(i)][1] for i in range(N_ITEMS)], dtype=np.int64)
    rows = []
    for row in frame:
        history = row["seen_history"]
        if history is None or len(history) == 0 or row["target"] is None:
            continue
        rows.append({"user": int(row["user"]), "anchor": int(history[-1]),
                     "target": int(row["target"]), "length": int(len(history))})
    strata = defaultdict(list)
    for index, row in enumerate(rows):
        strata[(int(l1[row["target"]]), row["length"])].append(index)
    rng = np.random.default_rng(SEED)
    donor_anchor = np.full(len(rows), -1, dtype=np.int64)
    matched = 0
    for key, members in strata.items():
        members = np.array(members)
        if len(members) < 2:
            continue
        for index in members:
            options = members[(rows[index]["user"] != np.array([rows[m]["user"] for m in members]))
                              & (l2[rows[index]["target"]] != np.array([l2[rows[m]["target"]] for m in members]))]
            if len(options) == 0:
                continue
            chosen = int(options[rng.integers(0, len(options))])
            donor_anchor[index] = rows[chosen]["anchor"]
            matched += 1
    return {"split": split, "rows": len(rows), "matched": matched,
            "pair_keys": np.array([r["anchor"] * N_ITEMS + r["target"] for r in rows], dtype=np.int64),
            "donor_anchor": donor_anchor}


def main() -> int:
    train = build("train")
    order = np.argsort(train["pair_keys"], kind="stable")
    np.savez_compressed(OUT / "DONORS_317_train.npz",
                        pair_keys=train["pair_keys"][order],
                        donor_anchor=train["donor_anchor"][order])
    valid = build("valid")
    summary = {"schema": "genrec.issue317.donors/1", "seed": SEED,
               "train": {"rows": train["rows"], "matched": train["matched"]},
               "valid": {"rows": valid["rows"], "matched": valid["matched"]},
               "reference_sid_sha256": __import__("hashlib").sha256(REFERENCE_SID.read_bytes()).hexdigest()}
    (OUT / "DONORS_317.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
