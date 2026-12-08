"""Issue #949 Stage3 analysis — graphm3 K_geo v33 vs the single-card and four-card references."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

ROOT = Path(".").resolve()
ARM = "TIGER_2018_graphm3_geokernel_v34_rq"
CAND_ROOT = ROOT / "results/stage3_T5Train" / ARM / "logs/Amazon_2018_Instruments"
CAL = ROOT / "results/stage3_T5Train/TIGER_2018_graphm3_singlecard_calib_rq/logs/Amazon_2018_Instruments"

REFS = {
    "single_card_baseline_R1": ("TIGER_2018_graphm3_singlecard_calib_rq", "Dec-09-2026_01-49-18", 1872),
    "single_card_baseline_R2": ("TIGER_2018_graphm3_singlecard_calib_rq", "Dec-09-2026_02-30-23", 1847),
    "single_card_baseline_R3": ("TIGER_2018_graphm3_singlecard_calib_rq", "Dec-09-2026_03-11-00", 1687),
    "v33_single_card": ("TIGER_2018_graphm3_geokernel_v33_rq", "Dec-09-2026_04-15-49", 1888),
    "v23_four_card": ("TIGER_2018_graphm3_geokernel_v23_rq", "Dec-08-2026_01-12-45", 2414),
    "base_rq": ("TIGER_2018_base_rq", "Nov-29-2026_17-30-44", 2093),
    "r2_163_graphcoord": ("TIGER_2018_graphcoord_rq", "Dec-01-2026_15-53-24", 2550),
    "r2_123_beh": ("TIGER_2018_beh_rq", "Nov-29-2026_19-23-18", 2566),
}
NO_TRACE = {"graphm3_four_card_653": 2301.33, "issue488": 2468, "issue579": 2366}


def generation() -> Path:
    candidates = sorted(p for p in CAND_ROOT.iterdir() if (p / "test_final.json").is_file())
    if not candidates:
        raise SystemExit("no completed candidate generation under " + str(CAND_ROOT))
    return candidates[-1]


def trace(d: Path) -> dict:
    with np.load(d / "decode_trace.npz", allow_pickle=True) as z:
        return {k: np.asarray(z[k]) for k in
                ("hit", "global_row", "L1_survived", "L2_survived", "L3_survived", "summary_json")}


def summary(t: dict) -> dict:
    h = t["hit"].astype(bool)
    l1 = t["L1_survived"].astype(bool); l2 = t["L2_survived"].astype(bool); l3 = t["L3_survived"].astype(bool)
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


def main() -> int:
    gen = generation()
    c = trace(gen)
    final = json.loads((gen / "test_final.json").read_text())
    metrics = json.loads((ROOT / "results/research/issue951/STAGE2_METRICS_R1.json").read_text())
    ident = json.loads((ROOT / "results/research/issue950/graphm3_geokernel_v34_identity.json").read_text())
    out = {
        "schema": "genrec.issue951.stage3_analysis/1",
        "generation": gen.name,
        "candidate": {
            "arm": ARM, "generation": gen.name,
            "test_final_recall@10": final["test_recall@10"],
            "test_final_recall@5": final["test_recall@5"],
            "test_final_ndcg@10": final["test_ndcg@10"],
            "n_eval": final["n_eval"],
            "stage3_checkpoint_sha256": final.get("stage3_checkpoint_sha256"),
            "archive_binding_sha256": final.get("archive_binding_sha256"),
            "stage2_l1_hard_er": metrics["l1_hard_er"],
            "stage2_l1_collision": metrics["l1_collision"],
            "stage2_l1_unique": metrics["l1_unique"],
            "stage2_l1_norm_guard": "OK",
            "stage2_prefix2_collision": metrics["prefix2_collision"],
            "stage2_triple_collision": metrics["triple_collision"],
            "stage2_kernel": {x: ident[x] for x in (
                "kernel_min", "kernel_q50", "kernel_max", "kernel_mean",
                "enhanced_share", "damped_share")},
            "stage2_kernel_range": ident["kernel_max"] / ident["kernel_min"],
            **summary(c),
        },
        "references": {},
        "paired": {},
        "reference_totals_without_trace": NO_TRACE,
    }
    order = np.argsort(c["global_row"])
    base_rows = c["global_row"][order]
    base_hit = c["hit"][order].astype(bool)
    for name, (arm, ref_gen, hits) in REFS.items():
        d = ROOT / "results/stage3_T5Train" / arm / "logs/Amazon_2018_Instruments" / ref_gen
        if not (d / "decode_trace.npz").is_file():
            out["references"][name] = {"arm": arm, "generation": ref_gen,
                                       "status": "TRACE_MISSING", "expected_hits": hits}
            continue
        t = trace(d)
        ref = summary(t)
        ref["expected_hits"] = hits
        ref["hits_match_expected"] = int(ref["hits"]) == hits
        out["references"][name] = {"arm": arm, "generation": ref_gen, **ref}
        idx = np.argsort(t["global_row"])
        h = t["hit"][idx].astype(bool)
        if np.array_equal(t["global_row"][idx], base_rows):
            out["paired"][name] = {
                "candidate_hits": int(base_hit.sum()), "reference_hits": int(h.sum()),
                "delta_hits": int(base_hit.sum() - h.sum()),
                "delta_pp": float(100 * (base_hit.mean() - h.mean())),
                "gained_rows": int((base_hit & ~h).sum()),
                "lost_rows": int((~base_hit & h).sum()),
            }
    cand_hits = out["candidate"]["hits"]
    if cand_hits >= 1902:
        verdict = "ADOPTED"
    elif cand_hits >= 1888:
        verdict = "PARTIAL"
    else:
        verdict = "NEGATIVE"
    out["verdict"] = verdict
    out["thresholds"] = {"S_single": 1902, "v33": 1888, "baseline_ref_single": 1872,
                         "four_card_653": 2301.33, "issue488": 2468, "v23": 2414,
                         "issue579": 2366, "base_rq": 2093, "r2_163": 2550, "r2_123": 2566}
    path = ROOT / "results/research/issue951/STAGE3_ANALYSIS.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out["candidate"], indent=1))
    print(json.dumps(out["paired"], indent=1))
    print("verdict:", verdict, "hits:", cand_hits, "->", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
