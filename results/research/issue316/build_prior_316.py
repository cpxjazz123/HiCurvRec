"""Issue #316: the frozen Laplace prior log P_train(L2 | L1)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path("/fs04/ar57/wenyu/GeneRec")
OUT = Path(__file__).resolve().parent
REFERENCE_SID = REPO / "results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq/result/item_sids.json"
ALPHA = 1.0
N_ITEMS = 9922


def main() -> int:
    raw = json.loads(REFERENCE_SID.read_text())
    l1 = np.array([raw[str(i)][0] for i in range(N_ITEMS)], dtype=np.int64)
    l2 = np.array([raw[str(i)][1] for i in range(N_ITEMS)], dtype=np.int64)
    legal = np.zeros((256, 256), dtype=bool)
    for item in range(N_ITEMS):
        legal[l1[item], l2[item]] = True
    frame = pq.read_table(REPO / "results/stage0_build_parquet_2018/train.parquet",
                          columns=["target"]).to_pylist()
    counts = Counter()
    for row in frame:
        target = int(row["target"])
        counts[(int(l1[target]), int(l2[target]))] += 1
    prior = np.full((256, 256), -1e9, dtype=np.float32)
    totals = np.array([sum(counts.get((c, d), 0) for d in range(256)) for c in range(256)])
    legal_count = legal.sum(axis=1)
    for c in range(256):
        denominator = totals[c] + ALPHA * legal_count[c]
        if denominator <= 0:
            continue
        for d in range(256):
            if legal[c, d]:
                prior[c, d] = np.log((counts.get((c, d), 0) + ALPHA) / denominator)
    np.savez_compressed(OUT / "PRIOR_316.npz", log_prior=prior, legal=legal)
    summary = {"schema": "genrec.issue316.prior/1", "alpha": ALPHA,
               "reference_sid_sha256": __import__("hashlib").sha256(REFERENCE_SID.read_bytes()).hexdigest(),
               "train_rows": len(frame), "legal_l1": int((legal_count > 0).sum()),
               "pairs_observed": len(counts),
               "prior_sha256": None}
    import hashlib
    summary["prior_sha256"] = hashlib.sha256((OUT / "PRIOR_316.npz").read_bytes()).hexdigest()
    minor = np.argmax(prior, axis=1)
    summary["majority_matches"] = int(sum(1 for c in range(256) if legal_count[c] > 0
                                          and counts.get((c, int(minor[c])), 0) > 0))
    (OUT / "PRIOR_316.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
