"""Issue #905: Stage4 comparison table for K_geo v30 vs the frozen references.

Reads the analysis (already recomputed from raw decode traces), adds the
Stage2 `er` where a persisted Stage2 metrics record exists, and writes a
single JSON table under results/research/issue903/.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(".").resolve()
A = json.loads((ROOT / "results/research/issue905/STAGE3_ANALYSIS.json").read_text())
C = A["candidate"]


def er(issue: str) -> float | None:
    p = ROOT / "results/research" / issue / "STAGE2_METRICS.json"
    if p.is_file():
        return json.loads(p.read_text()).get("l1_hard_er")
    return None


SUMMARY = {
    "v30_905": (C["hits"], C["stage2_l1_hard_er"]),
    "v29_903": (2402, er("issue903")),
    "v28_901": (2573, er("issue901")),
    "v27_898": (2537, er("issue898")),
    "v22_836": (2497, None),
    "baseline_ref_501": (2451, None),
    "expert_604": (2611, None),
    "expert_579": (2610, None),
    "base_rq": (2093, None),
    "r2_163_graphcoord": (2550, None),
    "r2_123_beh": (2566, None),
}
rows = []
for name, (hits, e) in SUMMARY.items():
    if name == "v30_905":
        block = C
        delta = 0
        gained = lost = 0
    else:
        block = A["references"][name]
        delta = C["hits"] - block["hits"]
        pair = A["paired"][name]
        gained = pair["gained_rows"]
        lost = pair["lost_rows"]
    rows.append({
        "arm": name, "hits": hits, "recall_at_10": round(hits / 24772, 6),
        "delta_vs_v30": delta, "gained_rows": gained, "lost_rows": lost,
        "first_loss": block["first_loss"],
        "conditional_L2_given_L1": block["conditional_L2_given_L1"],
        "conditional_L3_given_L2": block["conditional_L3_given_L2"],
        "er": e,
        "zero_hit_share": block["zero_hit_share"],
    })
out = {
    "schema": "genrec.issue905.stage4_compare/1",
    "rows": 24772,
    "candidate": {"arm": "TIGER_2018_graphwedge_geokernel_v30_rq",
                  "generation": "Dec-08-2026_10-56-35",
                  "hits": C["hits"], "recall_at_10": C["recall_at_10"],
                  "stage3_checkpoint_sha256": C["stage3_checkpoint_sha256"],
                  "stage2_l1_hard_er": C["stage2_l1_hard_er"],
                  "stage2_l3_collision": C["stage2_l3_collision"],
                  "kernel": C["kernel"], "rank_mismatches": C["rank_mismatches"]},
    "verdict_vs_2451": A["verdict"],
    "table": rows,
}
(ROOT / "results/research/issue905/STAGE4_COMPARE.json").write_text(
    json.dumps(out, indent=2) + "\n")
hdr = f'{"arm":<22}{"hits":>6}{"R@10":>9}{"d":>6}{"gain":>6}{"lost":>6}{"L1":>7}{"L2":>7}{"L3":>6}{"full":>6}{"L2|L1":>8}{"L3|L2":>8}{"er":>8}'
print(hdr)
for r in rows:
    f = r["first_loss"]
    print(f'{r["arm"]:<22}{r["hits"]:>6}{r["recall_at_10"]:>9.4f}{r["delta_vs_v30"]:>6}'
          f'{r["gained_rows"]:>6}{r["lost_rows"]:>6}{f["L1"]:>7}{f["L2"]:>7}{f["L3"]:>6}{f["full_SID"]:>6}'
          f'{r["conditional_L2_given_L1"]:>8.4f}{r["conditional_L3_given_L2"]:>8.4f}'
          f'{(r["er"] if r["er"] is not None else float("nan")):>8.3f}')
print("verdict vs 2451:", out["verdict_vs_2451"])
