"""Issue #719: reduce the three baseline calibration runs."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

REPO = next(p for p in Path(__file__).resolve().parents
            if (p / "tools/research/stage2/contract.py").is_file())
ARM = "TIGER_2018_graphrecip_rq"
ROOT = REPO / "results/stage3_T5Train" / ARM / "logs/Amazon_2018_Instruments"
PREFIX = "issue719_baseline_"


def main() -> None:
    runs = []
    for final in sorted(ROOT.glob("*/test_final.json")):
        payload = json.loads(final.read_text())
        run_id = str(payload.get("stage2_run_id") or "")
        if not run_id.startswith(PREFIX):
            continue
        runs.append({
            "run_id": run_id,
            "generation": str(final.parent.relative_to(REPO)),
            "hits": round(float(payload["test_recall@10"]) * int(payload["n_eval"])),
            "recall_at_10": float(payload["test_recall@10"]),
            "recall_at_5": float(payload["test_recall@5"]),
            "n_eval": int(payload["n_eval"]),
            "sid_sha256": payload.get("sid_sha256"),
        })
    if len(runs) != 3:
        raise SystemExit("expected 3 calibration generations, found %d" % len(runs))
    values = [row["hits"] for row in runs]
    baseline = max(values)
    report = {
        "schema": "genrec.issue719.calibration/1",
        "arm": ARM,
        "runs": runs,
        "range": {"min": min(values), "median": statistics.median(values), "max": baseline},
        "raw_500": 2132,
        "baseline_ref": baseline,
        "s_recip": baseline + 30,
        "recheck": {
            "issue716": {"hits": 2115, "passes": 2115 >= baseline + 30},
            "issue710": {"hits": 2105, "record_only": True},
        },
        "next": ("stage2_common_analysis" if 2115 >= baseline + 30
                 else "next_recip_expert_mechanism"),
    }
    out = REPO / "results/research/issue719/calibration.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
