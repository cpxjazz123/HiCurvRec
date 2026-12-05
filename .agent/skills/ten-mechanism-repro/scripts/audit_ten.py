#!/usr/bin/env python3
"""Alignment-first audit for the ten-mechanism reproduction.

Acceptance is whether the paper mechanism is implemented correctly on the
candidate's actual running path.  Formal Stage2, frozen Stage3, collision and
Recall@10 are experiment records: they are printed when present but never change
the verdict.

Verdicts
--------
ALIGNED
    The reference behaviours (forward, backward, stop-gradient, and code /
    residual / SID behaviour when the mechanism touches them) were checked on
    the real path with the same input, weights/codebook and upstream gradient,
    and every recorded behaviour passed.
MISALIGNED
    A concrete deviation exists: the evidence names the paper formula or author
    function, the candidate file/line, the observed deviation and the check that
    demonstrates it.  Only this verdict starts a repair.
UNVERIFIED
    Evidence is missing, stale (candidate source or config changed), incomplete,
    or the paper/code gap is not explained.

Evidence lookup is by candidate commit + actually enabled mechanism config +
reference version, not by a formal Stage2 SID.  Evidence files live in
``<evidence.dir>/<ARM>/alignment/*.json`` and carry:

    candidate  {tree, commit, source_digest, config_sha256, config}
    reference  {id, commit, symbols, equations}
    verdict    ALIGNED | MISALIGNED | UNVERIFIED
    alignment  {path: code|paper, behaviors: [{name, ..., passed: true}]}
    deviation  {candidate_file, candidate_lines, deviation, check}   (MISALIGNED)
    gap        "what evidence is missing"                            (UNVERIFIED)
    experiment_records  {sid_sha256, stage2_run, collision, stage3, r10}  (optional)

A matching ALIGNED evidence is sticky for the group (the group has finished its
alignment iteration); otherwise the newest matching evidence decides.  A tree
that changed without fresh evidence shows UNVERIFIED for the current candidate.

Usage
-----
    audit_ten.py [--repo DIR] [--json OUT] [--all] [--init-evidence]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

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
DEFAULT_REFERENCES = {
    "LETTER": "arXiv:2405.07314v3",
    "CoST": "arXiv:2404.14774v2",
    "QuaSID": "arXiv:2603.00632v1",
    "HG-Rec": "ICML'26 PMLR v306 zhang26ht",
    "Guided": "arXiv:2609.22227v1",
    "DRQ": "arXiv:2606.01844v1",
    "R3-VAE": "arXiv:2604.11440v3",
    "GRIT": "arXiv:2602.01140",
    "Rotation": "arXiv:2410.06424v2 + cfifty/rotation_trick@99104924",
    "QINCo": "arXiv:2401.14732 + facebookresearch/Qinco@5a324954",
}
EVIDENCE_DIR = "results/research/issue354/mechanism_evidence"
VERDICTS = ("ALIGNED", "MISALIGNED", "UNVERIFIED")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def load_settings(repo: str) -> dict:
    cfg = {
        "arms": list(DEFAULT_ARMS),
        "references": dict(DEFAULT_REFERENCES),
        "trees": {},
        "evidence_dir": EVIDENCE_DIR,
    }
    path = os.path.join(repo, "results/research/issue354/ACCEPTANCE.json")
    try:
        data = json.load(open(path, encoding="utf-8"))
    except Exception:
        return cfg
    alignment = data.get("alignment") or {}
    evidence = data.get("evidence") or {}
    cfg["evidence_dir"] = (alignment.get("evidence_dir")
                           or evidence.get("dir") or cfg["evidence_dir"])
    cfg["reference_root"] = alignment.get("reference_root", "reprodce_data")
    cfg["require_reference_artifacts"] = bool(
        alignment.get("require_reference_artifacts", True))
    cfg["sources"] = (data.get("reports") or {}).get(
        "sources", "reprodce_data/SOURCES.md")
    mechanisms = data.get("mechanisms") or []
    if mechanisms:
        cfg["arms"] = [(m["name"], m["arm"]) for m in mechanisms]
        for m in mechanisms:
            if m.get("tree"):
                cfg["trees"][m["arm"]] = m["tree"]
            if m.get("reference"):
                cfg["references"][m["name"]] = m["reference"]
    return cfg


def tree_for(repo: str, arm: str, cfg: dict) -> Path | None:
    declared = cfg["trees"].get(arm)
    if declared:
        candidate = Path(repo) / declared
        if (candidate / "train_rqvae.py").is_file():
            return candidate
    for base in ("stage2_RQ-VAE/reproduce", "stage2_RQ-VAE"):
        candidate = Path(repo) / base / arm
        if (candidate / "train_rqvae.py").is_file():
            return candidate
    return None


def source_digest(tree: Path) -> str:
    """Hash the candidate mechanism source (all .py outside tests) + config."""
    digest = hashlib.sha256()
    files = sorted(
        path for path in tree.rglob("*.py")
        if "__pycache__" not in path.parts and "tests" not in path.parts
    )
    config = tree / "config/train_config.json"
    if config.is_file():
        files.append(config)
    for path in files:
        digest.update(str(path.relative_to(tree)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def config_info(tree: Path) -> tuple[str | None, dict, str]:
    path = tree / "config/train_config.json"
    if not path.is_file():
        return None, {}, ""
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        config = {}
    return sha256_file(path), config, str(path)


def candidate_commit(repo: str, tree: Path) -> str:
    relative = os.path.relpath(tree, repo)
    try:
        out = subprocess.check_output(
            ["git", "-C", repo, "log", "-1", "--format=%H", "--", relative],
            text=True, stderr=subprocess.DEVNULL).strip()
        if out:
            return out
        return subprocess.check_output(
            ["git", "-C", repo, "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def candidate_info(repo: str, arm: str, cfg: dict) -> dict | None:
    tree = tree_for(repo, arm, cfg)
    if tree is None:
        return None
    config_sha, config, config_path = config_info(tree)
    return {
        "arm": arm,
        "tree": os.path.relpath(tree, repo),
        "commit": candidate_commit(repo, tree),
        "source_digest": source_digest(tree),
        "config_sha256": config_sha,
        "config": config,
        "config_path": config_path,
    }


def evidence_dir(repo: str, arm: str, cfg: dict) -> Path:
    return Path(repo) / cfg["evidence_dir"] / arm / "alignment"


def load_evidence(repo: str, arm: str, cfg: dict) -> list[dict]:
    base = evidence_dir(repo, arm, cfg)
    rows = []
    for path in sorted(base.glob("*.json")) if base.is_dir() else []:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        payload["_path"] = os.path.relpath(path, repo)
        payload["_mtime"] = path.stat().st_mtime
        rows.append(payload)
    return rows


def _norm(value) -> str:
    return os.path.normpath(str(value)) if value else ""


def evidence_matches(ev: dict, current: dict) -> bool:
    candidate = ev.get("candidate") or {}
    if _norm(candidate.get("tree")) and _norm(candidate.get("tree")) != _norm(current["tree"]):
        return False
    if candidate.get("source_digest") != current["source_digest"]:
        return False
    return (candidate.get("config_sha256") or None) == (current["config_sha256"] or None)


def reference_ok(repo: str, cfg: dict, reference: dict) -> tuple[bool, str]:
    """The reference must be derived from reprodce_data.

    The reference id must appear in the project SOURCES.md, and every declared
    artifact must live under the reprodce_data root with a matching sha256.
    """
    if not reference.get("id"):
        return False, "no reference id"
    sources = Path(repo) / cfg["sources"]
    if not sources.is_file():
        return False, f"reference index missing: {cfg['sources']}"
    text = sources.read_text(encoding="utf-8", errors="replace")
    token = str(reference["id"]).split()[0].strip("+,")
    if token and token not in text:
        return False, f"reference id not found in {cfg['sources']}: {token}"
    if not cfg["require_reference_artifacts"]:
        return True, ""
    artifacts = reference.get("artifacts") or []
    if not artifacts:
        return False, f"no {cfg['reference_root']} reference artifact"
    root = (Path(repo) / cfg["reference_root"]).resolve()
    for artifact in artifacts:
        relative = str(artifact.get("path", ""))
        path = Path(repo) / relative
        if not relative or not path.is_file():
            return False, f"reference artifact missing: {relative}"
        try:
            path.resolve().relative_to(root)
        except ValueError:
            return False, f"artifact outside {cfg['reference_root']}: {relative}"
        if artifact.get("sha256") != sha256_file(path):
            return False, f"reference artifact hash mismatch: {relative}"
    return True, ""


def judge_evidence(repo: str, cfg: dict, ev: dict) -> tuple[str, str]:
    verdict = str(ev.get("verdict", "")).upper()
    reference = ev.get("reference") or {}
    alignment = ev.get("alignment") or {}
    ref_ok, ref_reason = reference_ok(repo, cfg, reference)
    if verdict == "ALIGNED":
        behaviors = alignment.get("behaviors") or []
        if not ref_ok:
            return "UNVERIFIED", "ALIGNED evidence reference invalid: " + ref_reason
        if alignment.get("path") not in ("code", "paper"):
            return "UNVERIFIED", "ALIGNED evidence has no code/paper path"
        if not behaviors:
            return "UNVERIFIED", "ALIGNED evidence has no recorded behaviours"
        failed = [b.get("name", "?") for b in behaviors if not b.get("passed")]
        if failed:
            return "UNVERIFIED", "ALIGNED evidence has failing behaviours: " + ", ".join(failed)
        return "ALIGNED", ""
    if verdict == "MISALIGNED":
        deviation = ev.get("deviation") or {}
        missing = [key for key in ("candidate_file", "deviation", "check")
                   if not deviation.get(key)]
        if not ref_ok:
            return "UNVERIFIED", "MISALIGNED evidence reference invalid: " + ref_reason
        if missing:
            return "UNVERIFIED", "MISALIGNED evidence lacks: " + ", ".join(missing)
        return "MISALIGNED", ""
    if verdict == "UNVERIFIED":
        return "UNVERIFIED", ev.get("gap") or "evidence marked unverified"
    return "UNVERIFIED", f"unknown verdict {verdict!r}"


def audit(repo: str) -> list[dict]:
    cfg = load_settings(repo)
    groups = []
    for label, arm in cfg["arms"]:
        current = candidate_info(repo, arm, cfg)
        evidence = load_evidence(repo, arm, cfg)
        matched = [e for e in evidence if current and evidence_matches(e, current)]
        matched.sort(key=lambda e: (str(e.get("checked_at") or ""), e.get("_mtime", 0)),
                     reverse=True)
        if current is None:
            status, reason, chosen = "UNVERIFIED", "candidate tree missing", None
        elif not matched:
            status, reason, chosen = "UNVERIFIED", "no alignment evidence for this candidate/config", None
        else:
            status, reason = judge_evidence(repo, cfg, matched[0])
            chosen = matched[0]
        historical = [e for e in evidence if judge_evidence(repo, cfg, e)[0] == "ALIGNED"]
        group_status = "ALIGNED" if historical else status
        groups.append({
            "mechanism": label,
            "arm": arm,
            "reference": cfg["references"].get(label, ""),
            "group_status": group_status,
            "current": {
                "status": status,
                "reason": reason,
                "evidence": chosen["_path"] if chosen else "",
                "candidate": current,
            },
            "evidence_versions": [
                {
                    "path": e["_path"],
                    "verdict": judge_evidence(repo, cfg, e),
                    "matches_current": bool(current and evidence_matches(e, current)),
                    "reference": (e.get("reference") or {}).get("id", ""),
                    "checked_at": e.get("checked_at", ""),
                }
                for e in evidence
            ],
            "historical_aligned": [e["_path"] for e in historical],
        })
    return groups


def init_evidence(repo: str, cfg: dict) -> int:
    made = 0
    for label, arm in cfg["arms"]:
        current = candidate_info(repo, arm, cfg)
        if current is None:
            continue
        base = evidence_dir(repo, arm, cfg)
        base.mkdir(parents=True, exist_ok=True)
        reference = cfg["references"].get(label, "")
        slug = "".join(ch if ch.isalnum() else "_" for ch in reference)[:40]
        name = f"{current['commit'][:12] or 'nocmt'}__{(current['config_sha256'] or 'noconfig')[:12]}__{slug}.json"
        path = base / name
        if path.exists():
            continue
        payload = {
            "candidate": current,
            "reference": {"id": reference},
            "verdict": "UNVERIFIED",
            "alignment": {"path": "", "behaviors": []},
            "gap": "alignment evidence not written yet",
            "checked_at": "",
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
        made += 1
    return made


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="/home/wlia0047/ar57/wenyu/GeneRec")
    parser.add_argument("--json", default="")
    parser.add_argument("--all", action="store_true",
                        help="list every alignment evidence file for each arm")
    parser.add_argument("--init-evidence", action="store_true")
    args = parser.parse_args()

    cfg = load_settings(args.repo)
    if args.init_evidence:
        print(f"alignment evidence skeletons written: {init_evidence(args.repo, cfg)}")
        return 0

    groups = audit(args.repo)
    for group in groups:
        current = group["current"]
        candidate = current["candidate"] or {}
        print(f"== {group['mechanism']}  [{group['group_status']}]  ({group['arm']})")
        print(f"   candidate: {candidate.get('tree', '-')}  commit={candidate.get('commit', '-')[:12]}  "
              f"config={candidate.get('config_sha256', '-')[:12] if candidate.get('config_sha256') else '-'}")
        print(f"   current:   {current['status']}  reference={group['reference']}  "
              f"evidence={current['evidence'] or '-'}"
              + (f"  reason: {current['reason']}" if current["reason"] else ""))
        if group["historical_aligned"]:
            print(f"   historical ALIGNED: {', '.join(group['historical_aligned'])}")
        if args.all:
            for item in group["evidence_versions"]:
                print(f"     {item['path']}  verdict={item['verdict'][0]}"
                      f"  match={item['matches_current']}  {item['checked_at']}")

    aligned = [g["mechanism"] for g in groups if g["group_status"] == "ALIGNED"]
    misaligned = [g["mechanism"] for g in groups if g["group_status"] == "MISALIGNED"]
    unverified = [g["mechanism"] for g in groups if g["group_status"] == "UNVERIFIED"]
    print(f"\nALIGNED ({len(aligned)}/{len(groups)}): " + (", ".join(aligned) or "none"))
    print(f"MISALIGNED ({len(misaligned)}): " + (", ".join(misaligned) or "none"))
    print(f"UNVERIFIED ({len(unverified)}): " + (", ".join(unverified) or "none"))
    print("metrics are experiment records only; they do not change these verdicts")
    if args.json:
        Path(args.json).write_text(json.dumps(groups, indent=2, ensure_ascii=False) + "\n",
                                   encoding="utf-8")
        print("wrote", args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
