"""Issue #700: consolidate three Stage3 generations into the calibrated baseline range.

Reads results/research/issue700/generations.json: {"R1": "<generation>", ...}.
The original #498 draw is disclosed separately and excluded from the range.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
ARM = "TIGER_2018_graphffl_rq"
ROOT = REPO / "results/stage3_T5Train" / ARM / "logs/Amazon_2018_Instruments"
ORIGINAL = "Dec-02-2026_21-47-21"
LABELS = ("R1", "R2", "R3")


def trace(generation: str) -> dict:
    with np.load(ROOT / generation / "decode_trace.npz", allow_pickle=True) as z:
        return {k: np.asarray(z[k]) for k in ("hit", "global_row")}


def summary(t: dict) -> dict:
    h = t["hit"].astype(bool)
    return {"hits": int(h.sum()), "rows": int(len(h)), "recall_at_10": float(h.mean())}


def main() -> None:
    mapping = json.loads((REPO / "results/research/issue700/generations.json").read_text())
    traces = {label: trace(mapping[label]) for label in LABELS}
    base = trace(ORIGINAL)
    bi = np.argsort(base["global_row"])
    bh = base["hit"][bi].astype(bool)
    out = {
        "schema": "genrec.issue700.baseline_range/1",
        "arm": ARM, "runs": {}, "paired_vs_498": {},
        "original_498_excluded_from_range": {**summary(base), "generation": ORIGINAL},
    }
    for label in LABELS:
        t = traces[label]
        out["runs"][label] = {**summary(t), "generation": mapping[label]}
        ti = np.argsort(t["global_row"])
        h = t["hit"][ti].astype(bool)
        if np.array_equal(t["global_row"][ti], base["global_row"][bi]):
            out["paired_vs_498"][label] = {
                "reference_hits": int(bh.sum()), "candidate_hits": int(h.sum()),
                "delta_hits": int(h.sum() - bh.sum()),
                "delta_pp": float(100 * (h.mean() - bh.mean())),
                "gained_rows": int((h & ~bh).sum()), "lost_rows": int((~h & bh).sum()),
            }
    vals = [out["runs"][label]["hits"] for label in LABELS]
    out["range"] = {
        "min": int(min(vals)), "median": float(np.median(vals)),
        "max": int(max(vals)), "span": int(max(vals) - min(vals)),
        "source": "three reruns only; original 2,304 excluded",
    }
    out["calibrated"] = {
        "baseline_ref_ffl": int(max(vals)),
        "s_ffl": int(max(vals)) + 30,
        "rule": "baseline_ref = max(three reruns); S = baseline_ref + 30",
    }
    out["reevaluation"] = {
        "#683": {"hits": 2321, "passes": 2321 >= int(max(vals)) + 30},
        "#685": {"hits": 2264, "passes": 2264 >= int(max(vals)) + 30},
        "#665": {"hits": 2253, "passes": 2253 >= int(max(vals)) + 30},
    }
    path = REPO / "results/research/issue700/analysis.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
