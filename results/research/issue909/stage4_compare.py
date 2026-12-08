"""Issue #909: Stage4 comparison table for K_geo v28 on graphm4 vs the frozen m4 references.

Reads the analysis (already recomputed from raw decode traces), adds the
Stage2 `er` where a persisted Stage2 metrics record exists, and writes a
single JSON table under results/research/issue903/.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(".").resolve()
A = json.loads((ROOT / "results/research/issue909/STAGE3_ANALYSIS.json").read_text())
C = A["candidate"]


def er(issue: str) -> float | None:
    p = ROOT / "results/research" / issue / "STAGE2_METRICS.json"
    if p.is_file():
        return json.loads(p.read_text()).get("l1_hard_er")
    return None


SUMMARY = {
    "v28_m4_909": (C["hits"], C["stage2_l1_hard_er"]),
    "v20_828": (2372, None),
    "graphcoord_663": (2404, None),
    "baseline_ref_495": (2306, None),
    "base_rq": (2093, None),
    "r2_163_graphcoord": (2550, None),
    "r2_123_beh": (2566, None),
}
rows = []
for name, (hits, e) in SUMMARY.items():
    if name == "v28_m4_909":
        block = C
        delta = 0
        gained = lost = 0
    else:
        block = A["references"][name]
        delta = C["hits"] - hits
        pair = A["paired"].get(name)
        gained = pair["gained_rows"] if pair else None
        lost = pair["lost_rows"] if pair else None
    rows.append({
        "arm": name, "hits": hits, "recall_at_10": round(hits / 24772, 6),
        "delta_vs_v28_m4": delta, "gained_rows": gained, "lost_rows": lost,
        "first_loss": block.get("first_loss"),
        "conditional_L2_given_L1": block.get("conditional_L2_given_L1"),
        "conditional_L3_given_L2": block.get("conditional_L3_given_L2"),
        "er": e,
        "zero_hit_share": block.get("zero_hit_share"),
        "trace_status": block.get("status", "present"),
    })
out = {
    "schema": "genrec.issue909.stage4_compare/1",
    "rows": 24772,
    "candidate": {"arm": "TIGER_2018_graphm4_geokernel_v28_rq",
                  "generation": "Dec-08-2026_13-34-07",
                  "hits": C["hits"], "recall_at_10": C["recall_at_10"],
                  "stage3_checkpoint_sha256": C["stage3_checkpoint_sha256"],
                  "stage2_l1_hard_er": C["stage2_l1_hard_er"],
                  "stage2_l3_collision": C["stage2_l3_collision"],
                  "kernel": C["kernel"], "rank_mismatches": C["rank_mismatches"]},
    "verdict_vs_2451": A["verdict"],
    "table": rows,
}
(ROOT / "results/research/issue909/STAGE4_COMPARE.json").write_text(
    json.dumps(out, indent=2) + "\n")
hdr = f'{"arm":<22}{"hits":>6}{"R@10":>9}{"d":>6}{"gain":>6}{"lost":>6}{"L1":>7}{"L2":>7}{"L3":>6}{"full":>6}{"L2|L1":>8}{"L3|L2":>8}{"er":>8}'
print(hdr)
def _n(v, w=6, fmt=None):
    if v is None:
        return "—".rjust(w)
    return (fmt(v) if fmt else str(v)).rjust(w)

for r in rows:
    f = r["first_loss"] or {}
    print(f'{r["arm"]:<22}{r["hits"]:>6}{r["recall_at_10"]:>9.4f}{r["delta_vs_v28_m4"]:>6}'
          f'{_n(r["gained_rows"])}{_n(r["lost_rows"])}{_n(f.get("L1"),7)}{_n(f.get("L2"),7)}'
          f'{_n(f.get("L3"),6)}{_n(f.get("full_SID"),6)}'
          f'{_n(r["conditional_L2_given_L1"],8,lambda v: f"{v:.4f}")}'
          f'{_n(r["conditional_L3_given_L2"],8,lambda v: f"{v:.4f}")}'
          f'{_n(r["er"],8,lambda v: f"{v:.3f}")}'
          + ("  TRACE_MISSING" if r["trace_status"] != "present" else ""))
print("verdict vs 2306:", out["verdict_vs_2451"])
