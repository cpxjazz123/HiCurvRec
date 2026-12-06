"""Issue #729 Stage3 analysis: layer decomposition, paired swaps, unified kernel."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(".").resolve()
ARM = "TIGER_2018_graphrecip_unifiedcurv_v4_rq"
LOGS = ROOT / "results/stage3_T5Train" / ARM / "logs/Amazon_2018_Instruments"
generations = sorted((p for p in LOGS.iterdir() if (p / "test_final.json").is_file()),
                     key=lambda p: p.stat().st_mtime)
if not generations:
    raise SystemExit("no completed Stage3 generation")
CAND = generations[-1]
GEN = CAND.name
REFS = {
    "baseline_ref_719_r3b": ("TIGER_2018_graphrecip_rq", "Dec-06-2026_12-41-09"),
    "graphrecip_500": ("TIGER_2018_graphrecip_rq", "Dec-02-2026_22-11-59"),
    "graphrecip_710": ("TIGER_2018_graphrecip_signedgeo_rq", "Dec-06-2026_11-02-24"),
    "graphrecip_716": ("TIGER_2018_graphrecip_signedgeo_v2_rq", "Dec-06-2026_11-37-00"),
    "graphrecip_725": ("TIGER_2018_recipdualgeom_rq", "Dec-06-2026_13-07-39"),
    "graphrecip_727": ("TIGER_2018_graphrecip_overlapdamp_v2_rq", "Dec-06-2026_13-37-30"),
    "graphrecip_729": ("TIGER_2018_graphrecip_unifiedcurv_rq", "Dec-06-2026_14-03-34"),
    "graphrecip_730": ("TIGER_2018_graphrecip_unifiedcurv_v2_rq", "Dec-06-2026_14-27-14"),
    "graphrecip_732": ("TIGER_2018_graphrecip_unifiedcurv_v3_rq", "Dec-06-2026_14-49-50"),
    "base_rq": ("TIGER_2018_base_rq", "Nov-29-2026_17-30-44"),
    "r2_163": ("TIGER_2018_graphcoord_rq", "Dec-01-2026_15-53-24"),
    "r2_123": ("TIGER_2018_beh_rq", "Nov-29-2026_19-23-18"),
}
EXPECTED = {
    "baseline_ref_719_r3b": 2372, "graphrecip_500": 2132, "graphrecip_710": 2105,
    "graphrecip_716": 2115, "graphrecip_725": 2093, "graphrecip_727": 2183,
    "graphrecip_729": 2282, "graphrecip_730": 2231, "graphrecip_732": 2198, "base_rq": 2093, "r2_163": 2550, "r2_123": 2566,
}


def trace(d):
    with np.load(d / "decode_trace.npz", allow_pickle=True) as z:
        return {k: np.asarray(z[k]) for k in (
            "hit", "global_row", "L1_survived", "L2_survived", "L3_survived",
            "L1_rank", "L2_rank", "L3_rank")}


def summary(t):
    h = t["hit"].astype(bool); l1 = t["L1_survived"].astype(bool)
    l2 = t["L2_survived"].astype(bool); l3 = t["L3_survived"].astype(bool)
    return {"hits": int(h.sum()), "rows": int(len(h)), "recall_at_10": float(h.mean()),
            "first_loss": {"L1": int((~l1).sum()), "L2": int((l1 & ~l2).sum()),
                           "L3": int((l2 & ~l3).sum()), "full_SID": int((l3 & ~h).sum())},
            "conditional_L2_given_L1": float(l2[l1].mean()) if l1.any() else None,
            "conditional_L3_given_L2": float(l3[l2].mean()) if l2.any() else None,
            "conditional_full_given_L3": float(h[l3].mean()) if l3.any() else None,
            "zero_hit_share": {"L1": float((~l1).mean()), "L2": float((~l2).mean()),
                               "L3": float((~l3).mean()), "full": float((~h).mean())}}


c = trace(CAND)
final = json.loads((CAND / "test_final.json").read_text())
metrics = json.loads((ROOT / "results/research/issue734/stage2_metrics_r1.json").read_text())
out = {"schema": "genrec.issue734.stage3_analysis/1",
       "candidate": {"arm": ARM, "generation": GEN,
                     "test_final_recall@10": final["test_recall@10"],
                     "test_final_recall@5": final["test_recall@5"],
                     "stage2_l1_hard_er": metrics["l1_hard_er"],
                     "stage2_l3_collision": metrics["l3_collision"],
                     "kernel": metrics["kernel"], **summary(c)},
       "references": {}, "paired": {},
       "thresholds": {"baseline_ref_recip": 2372, "S_recip": 2402}}
order = np.argsort(c["global_row"]); base_rows = c["global_row"][order]
base_hit = c["hit"][order].astype(bool)
for name, (arm, gen) in REFS.items():
    d = ROOT / "results/stage3_T5Train" / arm / "logs/Amazon_2018_Instruments" / gen
    if not (d / "decode_trace.npz").is_file():
        continue
    t = trace(d); ref = summary(t)
    ref["expected_hits"] = EXPECTED[name]
    ref["hits_match_expected"] = int(ref["hits"]) == EXPECTED[name]
    out["references"][name] = {"arm": arm, "generation": gen, **ref}
    idx = np.argsort(t["global_row"]); h = t["hit"][idx].astype(bool)
    if np.array_equal(t["global_row"][idx], base_rows):
        out["paired"][name] = {"candidate_hits": int(base_hit.sum()),
                               "reference_hits": int(h.sum()),
                               "delta_hits": int(base_hit.sum() - h.sum()),
                               "delta_pp": float(100 * (base_hit.mean() - h.mean())),
                               "gained_rows": int((base_hit & ~h).sum()),
                               "lost_rows": int((~base_hit & h).sum())}
(ROOT / "results/research/issue734/STAGE3_ANALYSIS.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out["candidate"], indent=2)); print(json.dumps(out["paired"], indent=2))
