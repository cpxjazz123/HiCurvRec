"""Issue #818 Stage3 analysis — graphrecip v18 vs the reciprocal references.

All numbers recomputed from each generation's own decode trace; the frozen threshold is the
#719 reciprocal baseline three-run mean 2,234.33 hits (strictly greater to pass). Reuses the
issue-812 analysis path; only ARM/run/identity and the added v17 reference change.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(".").resolve()
ARM = "TIGER_2018_graphrecip_geokernel_v23_rq"
LOGS = ROOT / "results/stage3_T5Train" / ARM / "logs/Amazon_2018_Instruments"
gens = sorted((p for p in LOGS.iterdir() if (p / "test_final.json").is_file()),
              key=lambda p: p.stat().st_mtime)
if not gens:
    raise SystemExit("no completed generation")
CAND = gens[-1]
GEN = CAND.name

REFS = {
    "baseline_seed_a_719": ("TIGER_2018_graphrecip_rq", "Dec-06-2026_12-13-46", 2104),
    "baseline_seed_b_719": ("TIGER_2018_graphrecip_rq", "Dec-06-2026_12-26-55", 2227),
    "baseline_seed_c_719": ("TIGER_2018_graphrecip_rq", "Dec-06-2026_12-41-09", 2372),
    "stage1_729": ("TIGER_2018_graphrecip_unifiedcurv_rq", "Dec-06-2026_14-03-34", 2282),
    "v18_818": ("TIGER_2018_graphrecip_geokernel_v18_rq", "Dec-07-2026_19-47-49", 2313),
    "v9_772": ("TIGER_2018_graphrecip_geokernel_v9_rq", "Dec-06-2026_23-15-32", 2266),
    "v17_812": ("TIGER_2018_graphrecip_geokernel_v17_rq", "Dec-07-2026_18-40-38", 2120),
    "v16_809": ("TIGER_2018_graphrecip_geokernel_v16_rq", "Dec-07-2026_16-59-08", 2234),
    "v13_800": ("TIGER_2018_graphrecip_geokernel_v13_rq", "Dec-07-2026_14-56-30", 2186),
    "v14_803": ("TIGER_2018_graphrecip_geokernel_v14_rq", "Dec-07-2026_15-40-09", 2191),
    "v15_806": ("TIGER_2018_graphrecip_geokernel_v15_rq", "Dec-07-2026_16-22-37", 2165),
    "v8_768": ("TIGER_2018_graphrecip_geokernel_v8_rq", "Dec-06-2026_22-46-46", 2163),
    "v7_766": ("TIGER_2018_graphrecip_geokernel_v7_rq", "Dec-06-2026_22-18-16", 2164),
    "base_rq": ("TIGER_2018_base_rq", "Nov-29-2026_17-30-44", 2093),
    "r2_163_graphcoord": ("TIGER_2018_graphcoord_rq", "Dec-01-2026_15-53-24", 2550),
    "r2_123_beh": ("TIGER_2018_beh_rq", "Nov-29-2026_19-23-18", 2566),
}


def trace(d: Path) -> dict:
    with np.load(d / "decode_trace.npz", allow_pickle=True) as z:
        return {k: np.asarray(z[k]) for k in
                ("hit", "global_row", "L1_survived", "L2_survived", "L3_survived", "summary_json")}


def summary(t: dict) -> dict:
    h = t["hit"].astype(bool)
    l1 = t["L1_survived"].astype(bool)
    l2 = t["L2_survived"].astype(bool)
    l3 = t["L3_survived"].astype(bool)
    meta = json.loads(str(t["summary_json"].item()))
    return {
        "hits": int(h.sum()), "rows": int(len(h)), "recall_at_10": float(h.mean()),
        "first_loss": {"L1": int((~l1).sum()), "L2": int((l1 & ~l2).sum()),
                       "L3": int((l2 & ~l3).sum()), "full_SID": int((l3 & ~h).sum())},
        "conditional_L2_given_L1": float(l2[l1].mean()) if l1.any() else None,
        "conditional_L3_given_L2": float(l3[l2].mean()) if l2.any() else None,
        "zero_hit_share": {"L1": float((~l1).mean()), "L2": float((~l2).mean()),
                           "L3": float((~l3).mean()), "full": float((~h).mean())},
        "rank_mismatches": int(meta.get("rank_mismatches", -1)),
    }


c = trace(CAND)
final = json.loads((CAND / "test_final.json").read_text())
metrics = json.loads((ROOT / "results/research/issue844/stage2_metrics.json").read_text())
out = {
    "schema": "genrec.issue844.stage3_analysis/1",
    "candidate": {
        "arm": ARM, "generation": GEN,
        "test_final_recall@10": final["test_recall@10"],
        "test_final_recall@5": final["test_recall@5"],
        "test_final_ndcg@10": final["test_final_ndcg@10"] if "test_final_ndcg@10" in final else final["test_ndcg@10"],
        "test_final_ndcg@5": final["test_final_ndcg@5"] if "test_final_ndcg@5" in final else final["test_ndcg@5"],
        "stage3_checkpoint_sha256": final.get("stage3_checkpoint_sha256"),
        "archive_binding_sha256": final.get("archive_binding_sha256"),
        "stage2_l1_hard_er": metrics["l1_hard_er"],
        "stage2_l3_collision": metrics["l3_collision"],
        "kernel": {k: metrics["kernel"][k] for k in (
            "kernel_min", "kernel_q25", "kernel_q50", "kernel_q75", "kernel_max",
            "kernel_mean", "enhanced_share", "damped_share")},
        "kernel_max_abs_drift": metrics["kernel"]["audit"]["max_abs_drift"],
        **summary(c),
    },
    "references": {},
    "paired": {},
    "thresholds": {"baseline_ref_719_mean": 2234.33, "baseline_seed_a_719": 2104,
                   "baseline_seed_b_719": 2227, "baseline_seed_c_719": 2372,
                   "stage1_729": 2282, "v9_772": 2266, "v17_812": 2120, "v16_809": 2234,
                   "v13_800": 2186, "v14_803": 2191, "v15_806": 2165,
                   "v8_768": 2163, "v7_766": 2164,
                   "base_rq": 2093, "r2_163": 2550, "r2_123": 2566},
}
order = np.argsort(c["global_row"])
base_rows = c["global_row"][order]
base_hit = c["hit"][order].astype(bool)
for name, (arm, gen, hits) in REFS.items():
    d = ROOT / "results/stage3_T5Train" / arm / "logs/Amazon_2018_Instruments" / gen
    if not (d / "decode_trace.npz").is_file():
        continue
    t = trace(d)
    ref = summary(t)
    ref["expected_hits"] = hits
    ref["hits_match_expected"] = int(ref["hits"]) == hits
    out["references"][name] = {"arm": arm, "generation": gen, **ref}
    idx = np.argsort(t["global_row"])
    h = t["hit"][idx].astype(bool)
    if np.array_equal(t["global_row"][idx], base_rows):
        out["paired"][name] = {
            "candidate_hits": int(base_hit.sum()), "reference_hits": int(h.sum()),
            "delta_hits": int(base_hit.sum() - h.sum()),
            "delta_pp": float(100 * (base_hit.mean() - h.mean())),
            "gained_rows": int((base_hit & ~h).sum()), "lost_rows": int((~base_hit & h).sum()),
        }
out["verdict"] = "PASS" if out["candidate"]["hits"] > 2234.33 else "FAIL"
(ROOT / "results/research/issue844/STAGE3_ANALYSIS.json").write_text(
    json.dumps(out, indent=2) + "\n")
print(json.dumps(out["candidate"], indent=2))
print(json.dumps(out["paired"], indent=2))
print("threshold 2234.33 ->", out["verdict"])
