"""Issue #956: paired analysis of v36 vs the three k=64 Euclidean baseline runs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(".").resolve()
ARM = "TIGER_2018_graphrecip_geokernel_v36_rq"
GEN = "Dec-09-2026_11-00-04"
CAND = ROOT / "results/stage3_T5Train" / ARM / "logs/Amazon_2018_Instruments" / GEN

REFS = {
    "base_k64_R1": ("TIGER_2018_graphrecip_k64_base_rq", "Dec-09-2026_09-06-24", 2225),
    "base_k64_R2": ("TIGER_2018_graphrecip_k64_base_rq", "Dec-09-2026_09-44-29", 2194),
    "base_k64_R3": ("TIGER_2018_graphrecip_k64_base_rq", "Dec-09-2026_10-22-34", 2164),
}
DISCLOSE = {"v23_four_card": 2289, "frozen_k32_max": 2092, "base_rq": 2093,
            "r2_163": 2550, "r2_123": 2566}
THRESH = {"baseline_ref_single_k64": 2225, "S_single_k64": 2255}


def trace(d: Path) -> dict:
    with np.load(d / "decode_trace.npz", allow_pickle=True) as z:
        return {k: np.asarray(z[k]) for k in
                ("hit", "global_row", "L1_survived", "L2_survived", "L3_survived", "summary_json")}


def summary(t: dict) -> dict:
    h = t["hit"].astype(bool); l1 = t["L1_survived"].astype(bool)
    l2 = t["L2_survived"].astype(bool); l3 = t["L3_survived"].astype(bool)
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


def metrics(tag: str) -> dict:
    return json.loads((ROOT / f"results/research/issue956/STAGE2_METRICS_{tag}.json").read_text())


c = trace(CAND)
cfinal = json.loads((CAND / "test_final.json").read_text())
cm = metrics("V36")
ident = json.loads((ROOT / "results/research/issue955/graphrecip_geokernel_v36_identity.json").read_text())
cand = {
    "arm": ARM, "generation": GEN,
    "test_final_recall@10": cfinal["test_recall@10"],
    "test_final_recall@5": cfinal["test_recall@5"],
    "test_final_ndcg@10": cfinal["test_ndcg@10"], "n_eval": cfinal["n_eval"],
    "stage3_checkpoint_sha256": cfinal.get("stage3_checkpoint_sha256"),
    "sid_sha256": cm["sid_sha256"],
    "er": cm["l1_hard_er"], "l1_collision": cm["l1_collision"],
    "prefix2_collision": cm["prefix2_collision"], "l3_collision": cm["triple_collision"],
    "l1_unique": cm["l1_unique"], "valid": int(ident["valid"]),
    "kernel": {**{k: ident[k] for k in ("kernel_min", "kernel_q50", "kernel_max", "kernel_mean",
                                        "enhanced_share", "damped_share")},
               "dynamic_range": ident["kernel_max"] / ident["kernel_min"]},
    **summary(c),
}
out = {"schema": "genrec.issue956.stage3_analysis/1", "candidate": cand,
       "references": {}, "paired": {}, "disclosure": DISCLOSE, "thresholds": THRESH}
order = np.argsort(c["global_row"]); base_rows = c["global_row"][order]
base_hit = c["hit"][order].astype(bool)
for i, (name, (arm, gen, expected)) in enumerate(REFS.items(), 1):
    d = ROOT / "results/stage3_T5Train" / arm / "logs/Amazon_2018_Instruments" / gen
    t = trace(d); ref = summary(t)
    tag = f"BASE_R{i}"
    m = metrics(tag)
    ref.update({"arm": arm, "generation": gen, "expected_hits": expected,
                "hits_match_expected": ref["hits"] == expected, "sid_sha256": m["sid_sha256"],
                "er": m["l1_hard_er"], "l1_collision": m["l1_collision"],
                "prefix2_collision": m["prefix2_collision"],
                "l3_collision": m["triple_collision"], "l1_unique": m["l1_unique"]})
    out["references"][name] = ref
    idx = np.argsort(t["global_row"]); h = t["hit"][idx].astype(bool)
    if np.array_equal(t["global_row"][idx], base_rows):
        out["paired"][name] = {
            "candidate_hits": int(base_hit.sum()), "reference_hits": int(h.sum()),
            "delta_hits": int(base_hit.sum() - h.sum()),
            "delta_pp": float(100 * (base_hit.mean() - h.mean())),
            "gained_rows": int((base_hit & ~h).sum()), "lost_rows": int((~base_hit & h).sum()),
        }
if cand["hits"] >= THRESH["S_single_k64"]:
    verdict = "POSITIVE_TARGET_MET"
elif cand["hits"] >= THRESH["baseline_ref_single_k64"]:
    verdict = "PARTIAL_IMPROVEMENT"
else:
    verdict = "NEGATIVE"
out["guard"] = {"verdict": cm["l1_guard"]["verdict"], "l1_norm": cm["l1_guard"]["l1_norm"],
                "collapse": cm["l1_guard"]["verdict"] == "COLLAPSE"}
out["verdict"] = "COLLAPSE" if out["guard"]["collapse"] else verdict
(ROOT / "results/research/issue956/PAIRED_ANALYSIS.json").write_text(
    json.dumps(out, indent=2) + "\n")
print(json.dumps({"candidate_hits": cand["hits"], "verdict": out["verdict"],
                  "paired": out["paired"], "guard": out["guard"]}, indent=1))
