"""Issue #822 Stage3 analysis — directed graphffl v18 vs the FFL references.

All numbers recomputed from each generation's own decode trace; the frozen threshold is the
#700 three-run mean 2,279.00 hits (strictly greater to pass). Reuses the issue-818 analysis
path; only ARM/refs/five-motif summary change.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(".").resolve()
ARM = "TIGER_2018_graphffl_geokernel_v23_rq"
LOGS = ROOT / "results/stage3_T5Train" / ARM / "logs/Amazon_2018_Instruments"
gens = sorted((p for p in LOGS.iterdir() if (p / "test_final.json").is_file()),
              key=lambda p: p.stat().st_mtime)
if not gens:
    raise SystemExit("no completed generation")
CAND = gens[-1]
GEN = CAND.name

REFS = {
    "ffl_700_r1": ("TIGER_2018_graphffl_rq", "Dec-06-2026_08-42-58", 2307),
    "ffl_700_r2": ("TIGER_2018_graphffl_rq", "Dec-06-2026_08-57-46", 2206),
    "ffl_700_r3": ("TIGER_2018_graphffl_rq", "Dec-06-2026_09-10-38", 2324),
    "stage1_683": ("TIGER_2018_graphffl_directedcurv_rq", "Dec-06-2026_03-18-51", 2321),
    "v18_822": ("TIGER_2018_graphffl_geokernel_v18_rq", "Dec-07-2026_20-40-09", 2306),
    "v9_774": ("TIGER_2018_graphffl_geokernel_rq", "Dec-07-2026_00-17-40", 2437),
    "base_rq": ("TIGER_2018_base_rq", "Nov-29-2026_17-30-44", 2093),
    "r2_163_graphcoord": ("TIGER_2018_graphcoord_rq", "Dec-01-2026_15-53-24", 2550),
    "r2_123_beh": ("TIGER_2018_beh_rq", "Nov-29-2026_19-23-18", 2566),
}

FIVE_MOTIF = {
    "graphwedge_v11_786": ("TIGER_2018_graphwedge_geokernel_v11_rq",
                           "Dec-07-2026_11-22-41", 2569),
    "graphm4_v11_788": ("TIGER_2018_graphm4_geokernel_v11_rq",
                        "Dec-07-2026_12-03-58", 2340),
    "graphm3_v13_797": ("TIGER_2018_graphm3_geokernel_v13_rq",
                        "Dec-07-2026_14-15-35", 2344),
    "graphrecip_v18_818": ("TIGER_2018_graphrecip_geokernel_v18_rq",
                           "Dec-07-2026_19-47-49", 2313),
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
metrics = json.loads((ROOT / "results/research/issue848/stage2_metrics.json").read_text())
out = {
    "schema": "genrec.issue848.stage3_analysis/1",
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
        "directed_edges": metrics["kernel"]["audit"].get("directed_edges", metrics["kernel"]["audit"]["edges"]),
        "asymmetric_edges": metrics["kernel"]["audit"].get("asymmetric_edges", 0),
        **summary(c),
    },
    "references": {},
    "paired": {},
    "thresholds": {"baseline_ref_700_mean": 2279.00,
                   "ffl_700_r1": 2307, "ffl_700_r2": 2206, "ffl_700_r3": 2324,
                   "stage1_683": 2321, "v9_774": 2437, "base_rq": 2093,
                   "r2_163": 2550, "r2_123": 2566},
    "five_motif_summary": {},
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
for name, (arm, gen, hits) in FIVE_MOTIF.items():
    out["five_motif_summary"][name] = {"arm": arm, "generation": gen, "hits": hits}
out["five_motif_summary"]["graphffl_v18_822"] = {
    "arm": ARM, "generation": GEN, "hits": out["candidate"]["hits"]}
out["verdict"] = "PASS" if out["candidate"]["hits"] > 2279.00 else "FAIL"
(ROOT / "results/research/issue848/STAGE3_ANALYSIS.json").write_text(
    json.dumps(out, indent=2) + "\n")
print(json.dumps(out["candidate"], indent=2))
print(json.dumps(out["paired"], indent=2))
print("threshold 2279.00 ->", out["verdict"])
print(json.dumps(out["five_motif_summary"], indent=1))
