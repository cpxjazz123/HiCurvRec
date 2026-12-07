"""Issue #832 Stage3 analysis — v11 vs the wedge references.

All numbers recomputed from each generation's own decode trace; the frozen threshold is the
#501 Euclidean baseline 2,451 hits (strictly greater to pass).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(".").resolve()
ARM = "TIGER_2018_graphwedge_geokernel_v22_rq"
LOGS = ROOT / "results/stage3_T5Train" / ARM / "logs/Amazon_2018_Instruments"
gens = sorted((p for p in LOGS.iterdir() if (p / "test_final.json").is_file()),
              key=lambda p: p.stat().st_mtime)
if not gens:
    raise SystemExit("no completed generation")
CAND = gens[-1]
GEN = CAND.name

REFS = {
    "baseline_ref_501": ("TIGER_2018_graphwedge_rq", "Dec-02-2026_22-41-45", 2451),
    "v5_751": ("TIGER_2018_graphwedge_geokernel_v5_rq", "Dec-06-2026_19-54-47", 2541),
    "v10_784": ("TIGER_2018_graphwedge_geokernel_v10_rq", "Dec-07-2026_10-31-26", 2428),
    "v11_786": ("TIGER_2018_graphwedge_geokernel_v11_rq", "Dec-07-2026_11-22-41", 2569),
    "v21_832": ("TIGER_2018_graphwedge_geokernel_v21_rq", "Dec-07-2026_23-23-12", 2466),
    "v9_778": ("TIGER_2018_graphwedge_geokernel_v9_rq", "Dec-07-2026_01-15-41", 2415),
    "v1_741": ("TIGER_2018_graphwedge_geokernel_rq", "Dec-06-2026_17-27-36", 2478),
    "ref_739": ("TIGER_2018_graphwedge_unified_rq", "Dec-06-2026_16-41-28", 2459),
    "expert_604": ("TIGER_2018_graphwedge_orthogeospec_rq", "Dec-04-2026_14-31-34", 2611),
    "expert_579": ("TIGER_2018_graphwedge_riccisigned_v3_rq", "Dec-04-2026_04-31-37", 2610),
    "ref_647": ("TIGER_2018_graphwedge_overlapdamp_v2_rq", "Dec-05-2026_15-47-53", 2578),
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
metrics = json.loads((ROOT / "results/research/issue836/stage2_metrics.json").read_text())
out = {
    "schema": "genrec.issue836.stage3_analysis/1",
    "candidate": {
        "arm": ARM, "generation": GEN,
        "test_final_recall@10": final["test_recall@10"],
        "test_final_recall@5": final["test_recall@5"],
        "test_final_ndcg@10": final["test_final_ndcg@10"] if "test_final_ndcg@10" in final else final["test_ndcg@10"],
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
    "thresholds": {"baseline_ref_501": 2451.0, "v5_751": 2541, "v10_784": 2428, "v9_778": 2415,
                   "v1_741": 2478, "ref_739": 2459, "expert_604": 2611, "expert_579": 2610,
                   "ref_647": 2578, "base_rq": 2093, "r2_163": 2550, "r2_123": 2566},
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
out["verdict"] = "PASS" if out["candidate"]["hits"] > 2451.0 else "FAIL"
(ROOT / "results/research/issue836/STAGE3_ANALYSIS.json").write_text(
    json.dumps(out, indent=2) + "\n")
print(json.dumps(out["candidate"], indent=2))
print(json.dumps(out["paired"], indent=2))
print("threshold 2451 ->", out["verdict"])
