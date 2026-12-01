"""Audit the ten reproduction groups' dual acceptance (#354)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
GROUPS = [
    ("1 LETTER", ["letter4"]),
    ("2 CoST", ["cost2", "cost"]),
    ("3 QuaSID", ["quasid", "quas"]),
    ("4 HG-Rec", ["hyper", "hgre"]),
    ("5 Guided SID", ["guided"]),
    ("6 DRQ", ["drq"]),
    ("7 R3-VAE", ["r3"]),
    ("8 GRIT-VQ", ["grit"]),
    ("9 Rotation", ["rot"]),
    ("10 QINCo", ["qinco"]),
]


def stage2_runs(prefix):
    runs = []
    base = REPO / "results" / "stage2_RQ-VAE" / "_runs"
    for d in base.glob(f"*/TIGER_2018_{prefix}*"):
        sid = d / "result" / "item_sids.json"
        if sid.is_file():
            runs.append(sid)
    return runs


def stage3_finals(prefix):
    out = []
    for d in (REPO / "results" / "stage3_T5Train").glob(f"TIGER_2018_{prefix}*"):
        for f in d.rglob("test_final.json"):
            try:
                r = json.loads(f.read_text())
            except Exception:
                continue
            out.append((str(f.relative_to(REPO)), r.get("test_recall@10")))
    return out


def r2_arms():
    path = REPO / "results" / "research" / "issue139" / "r2_ledger.json"
    ledger = json.loads(path.read_text())
    return {str(e.get("arm")): num for num, e in ledger.items() if isinstance(e, dict)}


def tests(prefix):
    for base in (REPO / "stage2_RQ-VAE", REPO / "stage2_RQ-VAE" / "_archive"):
        tree = base / f"TIGER_2018_{prefix}_rq"
        if tree.is_dir():
            return len(list((tree / "tests").glob("test_*.py"))) if (tree / "tests").is_dir() else 0
    return 0


rows = []
r2 = r2_arms()
for name, prefixes in GROUPS:
    s2 = []
    s3 = []
    tcount = 0
    for p in prefixes:
        s2 += stage2_runs(p)
        s3 += stage3_finals(p)
        tcount += tests(p)
    best3 = max((v for _, v in s3 if v), default=None)
    r2nums = sorted({r2[a] for a in r2 for p in prefixes if a.startswith(f"TIGER_2018_{p}")}, key=str)
    rows.append({
        "group": name,
        "stage2_sids": len(s2),
        "stage3_finals": len(s3),
        "best_stage3_r10": best3,
        "r2": r2nums,
        "test_files": tcount,
    })
print(json.dumps(rows, indent=2, default=str))
