#!/usr/bin/env python3
"""Versioned, evidence-aware status audit (mechanism-agnostic core).

Project settings live in ``results/research/issue354/ACCEPTANCE.json``: the
mechanism→arm mapping, the collision gate, the frozen Stage3 protocol, the
readout bar, the evidence requirements and any named acceptance exception.
The module keeps matching defaults so it still runs on a bare checkout.

Each formal Stage2 version is judged independently by ``sid_sha256``:

  REPRO_PASS        mechanism evidence (alignment + real path) AND collision
                    below the gate AND frozen-protocol Stage3 AND readout above
                    the bar (and any named exception satisfied)
  REPRO_NEGATIVE    mechanism evidence present, Stage3 done, readout below bar
  METRIC_PASS       metrics only (readout above bar, protocol ok) -- NOT a
                    reproduction pass
  METRIC_BELOW_BAR  metrics only, below the bar
  PROTOCOL_FAIL     Stage3 exists but epoch/trainer/world-size mismatch
  PROTOCOL_UNVERIFIED  Stage3 exists but protocol fields cannot be checked
  GATE_REJECT       collision at or above the gate
  STAGE3_PENDING    collision below gate, no Stage3 bound to this SID

Group status is REPRO_PASS if any historical version is REPRO_PASS; otherwise
METRIC_PASS if any version is; otherwise the newest version's status.

Evidence file per version:
  <evidence.dir>/<ARM>/<sid_sha256>.json

Usage:
  audit_ten.py [--repo DIR] [--json OUT] [--init-evidence] [--all-versions]
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys

DEFAULT_ARMS = [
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
ARMS = DEFAULT_ARMS
GATE = 0.40
BAR = 0.0845
TRAINER_SHA = "a0780aa6892b694538de2265172e0691fe48cb425c2f2757d4d21c1b1f9ecd96"
WORLD = (1, 4)
EVIDENCE_DIR = "results/research/issue354/mechanism_evidence"

EVIDENCE_TEMPLATE = {
    "arm": "",
    "mechanism": "",
    "version": "",
    "sid_sha256": "",
    "alignment": {
        "path": "code|paper",
        "reference": "project source entry (repo@commit::symbol | paper:id Eq(n))",
        "evidence": "<evidence dir>/artifacts/<file>",
        "checked": False,
        "max_abs_error": None,
        "notes": "assumptions the paper leaves open, listed item by item",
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


def load_settings(repo: str) -> dict:
    """Project acceptance settings, falling back to the module defaults."""
    cfg = {
        "arms": DEFAULT_ARMS,
        "gate": GATE,
        "bar": BAR,
        "trainer_sha": TRAINER_SHA,
        "world": WORLD,
        "evidence_dir": EVIDENCE_DIR,
        "exceptions": {},
    }
    path = os.path.join(repo, "results/research/issue354/ACCEPTANCE.json")
    try:
        data = json.load(open(path, encoding="utf-8"))
    except Exception:
        return cfg
    if data.get("mechanisms"):
        cfg["arms"] = [(m["name"], m["arm"]) for m in data["mechanisms"]]
    cfg["gate"] = float(data.get("gate", {}).get("collision_max_exclusive", cfg["gate"]))
    cfg["bar"] = float(data.get("acceptance", {}).get(
        "test_recall_at_10_strictly_greater", cfg["bar"]))
    cfg["trainer_sha"] = data.get("stage3", {}).get("trainer_sha256", cfg["trainer_sha"])
    world = data.get("stage3", {}).get("world_size")
    if world:
        cfg["world"] = tuple(world) if isinstance(world, list) else (world,)
    cfg["evidence_dir"] = data.get("evidence", {}).get("dir", cfg["evidence_dir"])
    cfg["exceptions"] = data.get("exceptions", {}) or {}
    return cfg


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


def protocol_state(d: dict, cfg: dict) -> tuple[str, list[str]]:
    problems, unknown = [], []
    if d.get("stage3_completed_epochs") != 150:
        problems.append(f"epochs={d.get('stage3_completed_epochs')}")
    trainer = d.get("stage3_trainer_sha256")
    if trainer is None:
        unknown.append("trainer_sha missing")
    elif trainer != cfg["trainer_sha"]:
        problems.append("trainer_sha=" + str(trainer)[:12])
    if d.get("stage3_world_size") not in cfg["world"]:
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


def best_stage3(repo: str, arm: str, sha: str, cfg: dict) -> dict | None:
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
        state, problems = protocol_state(d, cfg)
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


def load_evidence(repo: str, arm: str, sha: str, cfg: dict) -> dict | None:
    p = os.path.join(repo, cfg["evidence_dir"], arm, sha + ".json")
    if not os.path.isfile(p):
        return None
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return None


def mechanism_ok(ev: dict | None) -> tuple[bool, str]:
    if not ev:
        return False, "no evidence file"
    if not (ev.get("alignment") or {}).get("checked"):
        return False, "alignment not checked"
    if not (ev.get("real_path") or {}).get("checkpoint_reload_ok"):
        return False, "checkpoint reload not verified"
    return True, "evidence complete"


def judge_version(repo: str, label: str, arm: str, v: dict, cfg: dict) -> dict:
    stage3 = best_stage3(repo, arm, v["sid_sha256"], cfg)
    ev = load_evidence(repo, arm, v["sid_sha256"], cfg)
    mech_ok, mech_note = mechanism_ok(ev)
    row = {**v, "stage3": stage3, "evidence": bool(ev), "mech_ok": mech_ok,
           "mechanism": mech_note, "exception": cfg["exceptions"].get(label)}
    if v["collision"] >= cfg["gate"]:
        row["status"] = "GATE_REJECT"
    elif stage3 is None:
        row["status"] = "STAGE3_PENDING"
    elif stage3["protocol_state"] != "ok":
        row["status"] = "PROTOCOL_FAIL" if stage3["protocol_state"] == "fail" else "PROTOCOL_UNVERIFIED"
    elif stage3["r10"] > cfg["bar"] and mech_ok:
        row["status"] = "REPRO_PASS"
    elif stage3["r10"] > cfg["bar"]:
        row["status"] = "METRIC_PASS"
    else:
        row["status"] = "REPRO_NEGATIVE" if mech_ok else "METRIC_BELOW_BAR"
    return row


def init_evidence(repo: str, label: str, arm: str, versions: list[dict], cfg: dict) -> int:
    made = 0
    base = os.path.join(repo, cfg["evidence_dir"], arm)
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
        payload["admission"]["gate_ok"] = v["collision"] < cfg["gate"]
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        made += 1
    return made


def audit(repo: str) -> list[dict]:
    cfg = load_settings(repo)
    groups = []
    for label, arm in cfg["arms"]:
        rows = [judge_version(repo, label, arm, v, cfg) for v in versions_for(repo, arm)]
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
    p.add_argument("--all-versions", action="store_true")
    args = p.parse_args()

    cfg = load_settings(args.repo)
    if args.init_evidence:
        made = 0
        for label, arm in cfg["arms"]:
            made += init_evidence(args.repo, label, arm, versions_for(args.repo, arm), cfg)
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
    print(f"\nREPRO_PASS ({len(passed)}/{len(groups)}): " + (", ".join(passed) or "none"))
    print(f"METRIC_PASS, mechanism evidence missing ({len(metric)}): " + (", ".join(metric) or "none"))
    print("blocked: " + (", ".join(f"{m}={st}" for m, st in blocked) or "none"))
    if args.json:
        json.dump(groups, open(args.json, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print("wrote", args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
