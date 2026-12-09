"""Issue #975: compare the three deterministic Phase B Stage3 results."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(".").resolve()
ARM = "TIGER_2018_base_rq_deterministic_calib_rq"
GENS = sys.argv[1:]
if not GENS:
    raise SystemExit("usage: analyze_phase_b.py <gen1> <gen2> <gen3>")
rows = []
for gen in GENS:
    d = ROOT / "results/stage3_T5Train" / ARM / "logs/Amazon_2018_Instruments" / gen
    final = json.loads((d / "test_final.json").read_text())
    rows.append({
        "generation": gen,
        "sid_sha256": final.get("sid_sha256"),
        "n_eval": final.get("n_eval"),
        "hits": round(final["test_recall@10"] * final["n_eval"]),
        "recall_at_10": final["test_recall@10"],
        "recall_at_5": final["test_recall@5"],
        "ndcg_at_10": final["test_ndcg@10"],
        "checkpoint_sha256": final.get("stage3_checkpoint_sha256"),
    })
hits = [r["hits"] for r in rows]
out = {
    "schema": "genrec.issue975.phase_b/1",
    "arm": ARM,
    "runs": rows,
    "bitwise": {
        "sid": len({r["sid_sha256"] for r in rows}) == 1,
        "hits": len(set(hits)) == 1,
        "recall_at_10": len({r["recall_at_10"] for r in rows}) == 1,
        "checkpoint": len({r["checkpoint_sha256"] for r in rows}) == 1,
    },
    "range": {"min": min(hits), "max": max(hits), "span": max(hits) - min(hits)},
    "note": "three independent 1000-epoch Stage2 runs share the same SID; Stage3 deterministic mode "
            "(FAST/compile off, strict flags) is verified here",
}
(ROOT / "results/research/issue975/PHASE_B_STAGE3.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out["bitwise"]), json.dumps(out["range"]))
