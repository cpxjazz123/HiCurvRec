"""Issue #351 (and #350) stepwise beam decomposition from the archived decode traces."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
BASE = REPO / "results/stage3_T5Train/TIGER_2018_beh_rq/logs/Amazon_2018_Instruments/Nov-29-2026_19-23-18"


def load(gen: Path):
    tr = np.load(gen / "decode_trace.npz", allow_pickle=False)
    order = np.argsort(tr["global_row"])
    return {k: tr[k][order] for k in ("L1_survived", "L2_survived", "L3_survived", "sid_in_final", "hit")}


def summarize(gen: Path) -> dict:
    t = load(gen)
    n = len(t["L1_survived"])
    stage = np.full(n, -1, dtype=np.int64)
    alive = np.ones(n, dtype=bool)
    for i, key in enumerate(("L1_survived", "L2_survived", "L3_survived"), start=1):
        lost = alive & ~t[key].astype(bool)
        stage[lost] = i - 1
        alive &= ~lost
    stage[alive & ~t["sid_in_final"].astype(bool)] = 3
    return {"rows": int(n), "l1_in_beam": float(t["L1_survived"].mean()),
            "l2_in_beam": float(t["L2_survived"].mean()), "l3_in_beam": float(t["L3_survived"].mean()),
            "sid_in_final": float(t["sid_in_final"].mean()), "hit": float(t["hit"].mean()),
            "first_drop": {"step1": int((stage == 0).sum()), "step2": int((stage == 1).sum()),
                            "step3": int((stage == 2).sum()), "final20": int((stage == 3).sum()),
                            "survived": int((stage == -1).sum())}}


def main() -> int:
    out = {}
    for tag, gen in (("baseline", BASE),
                     ("nbrvec", REPO / "results/stage3_T5Train/TIGER_2018_nbrvec_rq/logs/Amazon_2018_Instruments/Nov-30-2026_22-48-22"),
                     ("mixpred", REPO / "results/stage3_T5Train/TIGER_2018_mixpred_rq/logs/Amazon_2018_Instruments/Dec-01-2026_00-16-04")):
        out[tag] = summarize(gen)
    both = np.load(BASE / "decode_trace.npz")["L1_survived"]
    for tag in ("nbrvec", "mixpred"):
        gen = out[tag]
    (OUT / "STEPWISE_353.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
