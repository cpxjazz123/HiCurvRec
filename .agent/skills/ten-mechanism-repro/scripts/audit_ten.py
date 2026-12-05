#!/usr/bin/env python3
"""SID-bound status audit for the ten RQ-VAE mechanisms (GeneRec #354).

For each reproduce tree: take the newest formal Stage2 SID, compute its
three-code collision, and find the Stage3 result whose recorded ``sid_sha256``
matches exactly that SID. Same-named generations from other SIDs never mix.

Usage:
    python3 audit_ten.py [--repo /path/to/GeneRec] [--json out.json]
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys

ARMS = [
    ("LETTER", "TIGER_2018_letter5_rq"),
    ("CoST", "TIGER_2018_cost3_rq"),
    ("QuaSID", "TIGER_2018_quasid2_rq"),
    ("HG-Rec", "TIGER_2018_hgrec3_rq"),
    ("Guided", "TIGER_2018_guided_rq"),
    ("DRQ", "TIGER_2018_drqk_rq"),
    ("R3-VAE", "TIGER_2018_r3_rq"),
    ("GRIT", "TIGER_2018_grit3_rq"),
    ("Rotation", "TIGER_2018_rot2_rq"),
    ("QINCo", "TIGER_2018_qinco3_rq"),
]
GATE = 0.40
BAR = 0.0845


def collision(sid_path: str) -> float:
    import numpy as np

    sid = json.load(open(sid_path, encoding="utf-8"))
    codes = np.array(list(sid.values()), dtype=np.int64)
    triples = codes[:, :3]
    return float(1 - len({tuple(t) for t in triples.tolist()}) / len(triples))


def audit(repo: str) -> list[dict]:
    rows = []
    for label, arm in ARMS:
        sids = sorted(
            glob.glob(os.path.join(repo, "results/stage2_RQ-VAE/_runs/*/", arm, "result/item_sids.json")),
            key=os.path.getmtime,
        )
        if not sids:
            rows.append({"mechanism": label, "arm": arm, "state": "NO_STAGE2"})
            continue
        sid_path = sids[-1]
        sha = hashlib.sha256(open(sid_path, "rb").read()).hexdigest()
        coll = collision(sid_path)
        best = None
        for f in glob.glob(os.path.join(repo, "results/stage3_T5Train", arm, "logs/*/*/test_final.json")):
            try:
                d = json.load(open(f, encoding="utf-8"))
            except Exception:
                continue
            if d.get("sid_sha256") != sha:
                continue
            r = d.get("test_recall@10")
            if r is not None and (best is None or r > best[0]):
                best = (float(r), f.split(os.sep)[-2])
        if coll >= GATE:
            state = "GATE_REJECT"
        elif best is None:
            state = "GATE_OK_STAGE3_PENDING"
        elif best[0] > BAR:
            state = "PASS"
        else:
            state = "BELOW_BAR"
        rows.append({
            "mechanism": label,
            "arm": arm,
            "sid_sha256": sha,
            "collision": round(coll, 4),
            "stage3_r10": None if best is None else round(best[0], 5),
            "generation": None if best is None else best[1],
            "state": state,
        })
    return rows


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="/home/wlia0047/ar57/wenyu/GeneRec")
    p.add_argument("--json", default="")
    args = p.parse_args()
    rows = audit(args.repo)
    width = max(len(r["mechanism"]) for r in rows)
    print(f"{'mechanism':{width}s}  collision  R@10      state")
    for r in rows:
        coll = "-" if "collision" not in r else f"{r['collision']:.4f}"
        r10 = "-" if r.get("stage3_r10") is None else f"{r['stage3_r10']:.5f}"
        print(f"{r['mechanism']:{width}s}  {coll:>9s}  {r10:>8s}  {r['state']}")
    passed = [r["mechanism"] for r in rows if r["state"] == "PASS"]
    print(f"\nPASS ({len(passed)}/10, > {BAR}): " + (", ".join(passed) or "none"))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(rows, fh, indent=2, ensure_ascii=False)
        print("wrote", args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
