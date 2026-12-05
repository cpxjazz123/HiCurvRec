"""Issue #705: summarize the magnetic-Laplacian Stage3 generation."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
ARM = "TIGER_2018_graphffl_maglap_rq"
S_FFL = 2354
GENERATION = sys.argv[1]
ROOT = REPO / "results/stage3_T5Train" / ARM / "logs/Amazon_2018_Instruments" / GENERATION


def main() -> None:
    with np.load(ROOT / "decode_trace.npz", allow_pickle=True) as z:
        hit = np.asarray(z["hit"]).astype(bool)
    final = json.loads((ROOT / "test_final.json").read_text())
    hits = int(hit.sum())
    out = {
        "schema": "genrec.issue705.stage3/1", "arm": ARM, "generation": GENERATION,
        "hits": hits, "rows": int(len(hit)), "recall_at_10": float(hit.mean()),
        "test_recall@10": final["test_recall@10"], "sid_sha256": final["sid_sha256"],
        "stage2_run_id": final["stage2_run_id"],
        "s_ffl": S_FFL, "delta_hits": hits - S_FFL, "passes": hits > S_FFL,
    }
    path = REPO / "results/research/issue705/analysis.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
