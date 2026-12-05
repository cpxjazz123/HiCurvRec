import json
from pathlib import Path

import numpy as np

ROOT = Path(".").resolve()
ARM = "TIGER_2018_graphffl_overlapdamp_v2_rq"
LOGS = ROOT / "results/stage3_T5Train" / ARM / "logs/Amazon_2018_Instruments"
generations = sorted(
    (p for p in LOGS.iterdir() if (p / "test_final.json").is_file()),
    key=lambda p: p.stat().st_mtime,
)
if not generations:
    raise SystemExit("no completed Stage3 generation")
CAND = generations[-1]
GEN = CAND.name
REFS = {
    "graphffl_498": ("TIGER_2018_graphffl_rq", "Dec-02-2026_21-47-21"),
    "base_rq": ("TIGER_2018_base_rq", "Nov-29-2026_17-30-44"),
    "r2_163": ("TIGER_2018_graphcoord_rq", "Dec-01-2026_15-53-24"),
    "r2_123": ("TIGER_2018_beh_rq", "Nov-29-2026_19-23-18"),
    "graphwedge_647": ("TIGER_2018_graphwedge_overlapdamp_v2_rq", "Dec-05-2026_15-47-53"),
    "graphm3_648": ("TIGER_2018_graphm3_overlapdamp_v2_rq", "Dec-05-2026_16-25-41"),
    "graphm4_663": ("TIGER_2018_graphm4_overlapdamp_v2_rq", "Dec-05-2026_19-19-28"),
}


def trace(d):
    with np.load(d / "decode_trace.npz", allow_pickle=True) as z:
        return {k: np.asarray(z[k]) for k in (
            "hit", "global_row", "L1_survived", "L2_survived", "L3_survived",
            "L1_rank", "L2_rank", "L3_rank",
        )}


def summary(t):
    h = t["hit"].astype(bool)
    l1 = t["L1_survived"].astype(bool)
    l2 = t["L2_survived"].astype(bool)
    l3 = t["L3_survived"].astype(bool)
    return {
        "hits": int(h.sum()),
        "rows": int(len(h)),
        "recall_at_10": float(h.mean()),
        "first_loss": {
            "L1": int((~l1).sum()),
            "L2": int((l1 & ~l2).sum()),
            "L3": int((l2 & ~l3).sum()),
            "full_SID": int((l3 & ~h).sum()),
        },
        "conditional_L2_given_L1": float(l2[l1].mean()) if l1.any() else None,
        "conditional_L3_given_L2": float(l3[l2].mean()) if l2.any() else None,
        "conditional_full_given_L3": float(h[l3].mean()) if l3.any() else None,
        "zero_hit_share": {
            "L1": float((~l1).mean()),
            "L2": float((~l2).mean()),
            "L3": float((~l3).mean()),
            "full": float((~h).mean()),
        },
    }


c = trace(CAND)
final = json.loads((CAND / "test_final.json").read_text())
out = {
    "schema": "genrec.issue665.stage3_analysis/1",
    "candidate": {
        "arm": ARM,
        "generation": GEN,
        "test_final_recall@10": final["test_recall@10"],
        "test_final_recall@5": final["test_recall@5"],
        **summary(c),
    },
    "references": {},
    "paired": {},
}
order = np.argsort(c["global_row"])
base_rows = c["global_row"][order]
base_hit = c["hit"][order].astype(bool)
for name, (arm, gen) in REFS.items():
    d = ROOT / "results/stage3_T5Train" / arm / "logs/Amazon_2018_Instruments" / gen
    if not (d / "decode_trace.npz").is_file():
        continue
    t = trace(d)
    out["references"][name] = {"arm": arm, "generation": gen, **summary(t)}
    idx = np.argsort(t["global_row"])
    h = t["hit"][idx].astype(bool)
    if np.array_equal(t["global_row"][idx], base_rows):
        out["paired"][name] = {
            "candidate_hits": int(base_hit.sum()),
            "reference_hits": int(h.sum()),
            "delta_hits": int(base_hit.sum() - h.sum()),
            "delta_pp": float(100 * (base_hit.mean() - h.mean())),
            "gained_rows": int((base_hit & ~h).sum()),
            "lost_rows": int((~base_hit & h).sum()),
        }
Path("results/research/issue665/stage3_analysis.json").write_text(
    json.dumps(out, indent=2) + "\n"
)
print(json.dumps(out["candidate"], indent=2))
print(json.dumps(out["paired"], indent=2))
