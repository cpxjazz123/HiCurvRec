"""Issue #378 Stage3 analysis from the frozen predictions (no retraining)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "results" / "research" / "issue369"))
import analyze_369 as A  # noqa: E402

OUT = Path(__file__).resolve().parent / "ANALYSIS_382.json"
TARGET = REPO / "results" / "stage3_T5Train" / "TIGER_2018_graphcoord2_rq"
REFS = {
    "base": REPO / "results/stage3_T5Train/TIGER_2018_base_rq/logs/Amazon_2018_Instruments/Nov-29-2026_17-30-44",
    "beh": REPO / "results/stage3_T5Train/TIGER_2018_beh_rq/logs/Amazon_2018_Instruments/Nov-29-2026_19-23-18",
    "hop2diff": REPO / "results/stage3_T5Train/TIGER_2018_hop2diff_rq/logs/Amazon_2018_Instruments/Dec-01-2026_14-02-05",
}


def main() -> None:
    final, payload, rows = A.load_rows(TARGET)
    summary = A.summarize(rows)
    report = {
        "issue": 378,
        "target": {
            "test_final": str(final),
            "predictions": payload.get("predictions"),
            "recall@10": summary["recall@10"],
            "rows": summary["rows"],
            "summary": summary,
        },
        "references": {},
    }
    for name, root in REFS.items():
        if not root.is_dir():
            report["references"][name] = {"status": "MISSING", "path": str(root)}
            continue
        ref_final, ref_payload, ref_rows = A.load_rows(root)
        report["references"][name] = {
            "test_final": str(ref_final),
            "predictions": ref_payload.get("predictions"),
            "recall@10": A.summarize(ref_rows)["recall@10"],
            "summary": A.summarize(ref_rows),
        }
    OUT.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"target_recall": report["target"]["recall@10"],
                      "references": {k: v.get("recall@10") for k, v in report["references"].items()}},
                     indent=1))
    print("record", OUT)


if __name__ == "__main__":
    main()
