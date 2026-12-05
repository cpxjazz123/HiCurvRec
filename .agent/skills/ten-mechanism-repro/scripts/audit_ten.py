#!/usr/bin/env python3
"""Versioned, evidence-aware status audit for the ten RQ-VAE mechanisms (#354).

Each formal Stage2 version is judged independently by ``sid_sha256``:

  REPRO_PASS        mechanism evidence (alignment + real path) AND collision<0.40
                    AND frozen-protocol Stage3 AND R@10>0.0845
  REPRO_NEGATIVE    mechanism evidence present, Stage3 done, R@10<=0.0845
  METRIC_PASS       metrics only (R@10>0.0845, protocol ok) -- NOT a reproduction pass
  METRIC_BELOW_BAR  metrics only, R@10<=0.0845
  PROTOCOL_FAIL     Stage3 exists but epoch/trainer/world-size do not match the freeze
  GATE_REJECT       collision>=0.40 (waive runs stay out-of-gate)
  STAGE3_PENDING    collision<0.40, no Stage3 bound to this SID

Group status is REPRO_PASS if any historical version is REPRO_PASS; otherwise the
newest version's status. Nothing is inferred from names.

Evidence file per version:
  results/research/issue354/mechanism_evidence/<ARM>/<sid_sha256>.json

Usage:
  audit_ten.py [--repo DIR] [--json OUT] [--init-evidence]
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
TRAINER_SHA = "a0780aa6892b694538de2265172e0691fe48cb425c2f2757d4d21c1b1f9ecd96"

EVIDENCE_TEMPLATE = {
    "arm": "",
    "mechanism": "",
    "version": "",
    "sid_sha256": "",
    "alignment": {
        "path": "code|paper",
        "reference": "SOURCES.md entry (repo@commit::symbol | arXiv:id Eq(n))",
        "evidence": "results/research/issue354/mechanism_evidence/artifacts/<file>",
        "checked": False,
        "max_abs_error": None,
        "notes": "论文未指定处的适配假设逐条列出",
    },
    "real_path": {
        "entry": "",
        "source_digest": "",
        "export_manifest_sha256": "",
        "checkpoint_reload_ok": False,
        "evidence": "",
    },
    "admission": {"collision": None, "gate_ok": False, "record": ""},
    "stage3": {"generation": "", "r10": None, "protocol_ok": False, "binding_ok": False},
}


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def collision(sid_path: str) -> float:
    import numpy as np

    sid = json.load(open(sid_path, encoding="utf-8"))
    codes = np.array(list(sid.values()), dtype=np.int64)
    triples = codes[:, :3]
    return float(1 - len({tuple(t) for t in triples.tolist()}) / len(triples))


def protocol_ok(d: dict) -> tuple[str, list[str]]:
    """Return (state, detail): state is ok / fail / unknown."""
    problems, unknown = [], []
    if d.get("stage3_completed_epochs") != 150:
        problems.append(f"epochs={d.get('stage3_completed_epochs')}")
    trainer = d.get("stage3_trainer_sha256")
    if trainer is None:
        unknown.append("trainer_sha missing")
    elif trainer != TRAINER_SHA:
        problems.append("trainer_sha=" + str(trainer)[:12])
    if d.get("stage3_world_size") not in (1, 4):
        problems.append(f"world={d.get('stage3_world_size')}")
    if problems:
        return "fail", problems
    if unknown:
        return "unknown", unknown
    return "ok", []


def versions_for(repo: str, arm: str) -> list[dict]:
    runs = glob.glob(os.path.join(repo, "results/stage2_RQ-VAE/_runs/*/", arm, "result/item_sids.json"))
    runs.sort(key=os.path.getmtime, reverse=True)
    seen, out = set(), []
    for sid_path in runs:
        sha = sha256_file(sid_path)
        if sha in seen:
            continue
        seen.add(sha)
        run_id = sid_path.split(os.sep)[-4]
        out.append({
            "run_id": run_id,
            "sid_path": sid_path,
            "sid_sha256": sha,
            "collision": round(collision(sid_path), 4),
        })
    return out


def best_stage3(repo: str, arm: str, sha: str) -> dict | None:
    best = None
    for f in glob.glob(os.path.join(repo, "results/stage3_T5Train", arm, "logs/*/*/test_final.json")):
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        if d.get("sid_sha256") != sha:
            continue
        r = d.get("test_recall@10")
        if r is None:
            continue
        state, problems = protocol_ok(d)
        cand = {
            "r10": float(r),
            "generation": f.split(os.sep)[-2],
            "protocol_state": state,
            "protocol_problems": problems,
            "path": f,
        }
        def rank(c):
            return (1 if c["protocol_state"] == "ok" else 0, c["r10"])
        if best is None or rank(cand) > rank(best):
            best = cand
    return best


def load_evidence(repo: str, arm: str, sha: str) -> dict | None:
    p = os.path.join(repo, "results/research/issue354/mechanism_evidence", arm, sha + ".json")
    if not os.path.isfile(p):
        return None
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return None


def mechanism_ok(ev: dict | None) -> tuple[bool, str]:
    if not ev:
        return False, "no evidence file"
    align = ev.get("alignment") or {}
    real = ev.get("real_path") or {}
    if not align.get("checked"):
        return False, "alignment not checked"
    if not real.get("checkpoint_reload_ok"):
        return False, "checkpoint reload not verified"
    return True, "evidence complete"


def judge_version(repo: str, arm: str, v: dict) -> dict:
    stage3 = best_stage3(repo, arm, v["sid_sha256"])
    ev = load_evidence(repo, arm, v["sid_sha256"])
    mech_ok, mech_note = mechanism_ok(ev)
    row = {**v, "stage3": stage3, "evidence": bool(ev), "mech_ok": mech_ok, "mechanism": mech_note}
    if v["collision"] >= GATE:
        row["status"] = "GATE_REJECT"
    elif stage3 is None:
        row["status"] = "STAGE3_PENDING"
    elif stage3["protocol_state"] != "ok":
        row["status"] = "PROTOCOL_FAIL" if stage3["protocol_state"] == "fail" else "PROTOCOL_UNVERIFIED"
    elif stage3["r10"] > BAR:
        row["status"] = "REPRO_PASS" if mech_ok else "METRIC_PASS"
    else:
        row["status"] = "REPRO_NEGATIVE" if mech_ok else "METRIC_BELOW_BAR"
    return row


def init_evidence(repo: str, label: str, arm: str, versions: list[dict]) -> int:
    made = 0
    base = os.path.join(repo, "results/research/issue354/mechanism_evidence", arm)
    os.makedirs(base, exist_ok=True)
    for v in versions:
        path = os.path.join(base, v["sid_sha256"] + ".json")
        if os.path.exists(path):
            continue
        payload = json.loads(json.dumps(EVIDENCE_TEMPLATE))
        payload.update({
            "arm": arm,
            "mechanism": label,
            "version": v["run_id"],
            "sid_sha256": v["sid_sha256"],
        })
        payload["admission"]["collision"] = v["collision"]
        payload["admission"]["gate_ok"] = v["collision"] < GATE
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        made += 1
    return made


def audit(repo: str) -> list[dict]:
    groups = []
    for label, arm in ARMS:
        versions = versions_for(repo, arm)
        rows = [judge_version(repo, arm, v) for v in versions]
        statuses = {r["status"] for r in rows}
        if "REPRO_PASS" in statuses:
            group = "REPRO_PASS"
        elif "METRIC_PASS" in statuses:
            group = "METRIC_PASS"
        elif rows:
            group = rows[0]["status"]
        else:
            group = "NO_STAGE2"
        groups.append({"mechanism": label, "arm": arm, "group_status": group, "versions": rows})
    return groups


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="/home/wlia0047/ar57/wenyu/GeneRec")
    p.add_argument("--json", default="")
    p.add_argument("--init-evidence", action="store_true")
    p.add_argument("--all-versions", action="store_true", help="print every version, not just the newest")
    args = p.parse_args()

    if args.init_evidence:
        made = 0
        for label, arm in ARMS:
            made += init_evidence(args.repo, label, arm, versions_for(args.repo, arm))
        print(f"evidence skeletons written: {made}")
        return 0

    groups = audit(args.repo)
    for g in groups:
        print(f"== {g['mechanism']}  [{g['group_status']}]  ({g['arm']})")
        rows = g["versions"] if args.all_versions else g["versions"][:1]
        for r in rows:
            s = r.get("stage3") or {}
            r10 = "-" if s.get("r10") is None else f"{s['r10']:.5f}"
            proto = "-" if not s else (s["protocol_state"] if s["protocol_state"] == "ok" else
                                       s["protocol_state"].upper() + ":" + ",".join(s["protocol_problems"]))
            print(f"   {r['run_id']}  coll={r['collision']:.4f}  R@10={r10}  proto={proto}  "
                  f"mech={'ok' if r['mech_ok'] else r['mechanism']}  -> {r['status']}")
        extra = [r for r in g["versions"][1:] if r["status"] == "REPRO_PASS"]
        if not args.all_versions and extra:
            print(f"   historical REPRO_PASS: {', '.join(r['run_id'] for r in extra)}")

    passed = [g["mechanism"] for g in groups if g["group_status"] == "REPRO_PASS"]
    metric = [g["mechanism"] for g in groups if g["group_status"] == "METRIC_PASS"]
    blocked = [(g["mechanism"], g["group_status"]) for g in groups
               if g["group_status"] not in ("REPRO_PASS", "METRIC_PASS")]
    print(f"\nREPRO_PASS ({len(passed)}/10): " + (", ".join(passed) or "none"))
    print(f"METRIC_PASS, mechanism evidence missing ({len(metric)}): " + (", ".join(metric) or "none"))
    print("blocked: " + (", ".join(f"{m}={st}" for m, st in blocked) or "none"))
    if args.json:
        json.dump(groups, open(args.json, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print("wrote", args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
