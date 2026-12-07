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
    gap        "what evidence is missing"                           (UNVERIFIED)
    experiment_records  {sid_sha256, stage2_run, collision, stage3, r10}  (optional)

Schema ``genrec.alignment/2`` (Issue #814) additionally requires:

    adaptation  {adaptation_level: exact|approximate_adaptation,
                 information_loss (approximate only),
                 parameter_alignment (required for paper AND code paths;
                   batch_size, lr, step_per_epoch, loss_weights)}
    scale_audit {losses, grad_norm_share (each needs a primary key),
                 normalization_checked, imbalance_note}
    dynamics_sentinel {epochs>=50, metrics; collision>0.40 or K_eff<=1.1 warns}

Evidence without a ``schema`` field is audited with the original v1 rules, so
every archived verdict keeps its historical meaning.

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

# Issue #814: v2 evidence keeps the fair-evaluation boundary frozen but makes
# the paper-coupled optimisation parameters explicit, and adds the 1-epoch
# scale audit plus the short-run dynamics sentinel.  v1 evidence (no schema)
# keeps the original behaviour byte-for-byte.
SCHEMA_V2 = "genrec.alignment/2"
ADAPTATION_LEVELS = ("exact", "approximate_adaptation")
PRIMARY_LOSS_KEYS = {
    "recon", "reconstruction", "codebook", "commit", "commitment",
    "quant", "quantization",
}
AUXILIARY_GRAD_SHARE_LIMIT = 0.9
AUXILIARY_RATIO_LIMIT = 10.0
DYNAMICS_MIN_EPOCHS = 50
DYNAMICS_COLLISION_LIMIT = 0.40
DYNAMICS_KEFF_LIMIT = 1.1
REQUIRED_PARAMETER_KEYS = ("batch_size", "lr", "step_per_epoch", "loss_weights")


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


def _scale_audit(ev: dict) -> dict | None:
    """1-epoch loss / gradient-norm audit, top-level or under alignment."""
    scale = ev.get("scale_audit")
    if scale is None:
        scale = (ev.get("alignment") or {}).get("scale_audit")
    return scale if isinstance(scale, dict) else None


def _dynamics_sentinel(ev: dict) -> dict | None:
    """50-100 epoch dynamics sentinel, top-level or under alignment."""
    sentinel = ev.get("dynamics_sentinel")
    if sentinel is None:
        sentinel = (ev.get("alignment") or {}).get("dynamics_sentinel")
    return sentinel if isinstance(sentinel, dict) else None


def _parameter_entry_ok(value) -> bool:
    """A parameter entry must state paper/candidate values or a reason."""
    if isinstance(value, dict):
        return any(value.get(key) not in (None, "", [], {}) for key in ("paper", "candidate", "reason"))
    return value not in (None, "", [], {})


def _parameter_table_problems(table) -> list[str]:
    if not isinstance(table, dict) or not table:
        return ["v2 evidence lacks adaptation.parameter_alignment"]
    problems: list[str] = []
    missing = [key for key in REQUIRED_PARAMETER_KEYS
               if key not in table or table[key] in (None, "", [], {})]
    if missing:
        problems.append(
            "parameter_alignment lacks required core keys: " + ", ".join(missing))
    for key in ("batch_size", "lr", "step_per_epoch"):
        if key in table and not _parameter_entry_ok(table[key]):
            problems.append(
                "parameter_alignment.%s must state paper/candidate values or a reason" % key)
    weights = table.get("loss_weights")
    if weights is not None:
        if not isinstance(weights, dict) or not weights:
            problems.append("parameter_alignment.loss_weights must be a non-empty mapping")
        else:
            bad = [name for name, entry in weights.items() if not _parameter_entry_ok(entry)]
            if bad:
                problems.append(
                    "parameter_alignment.loss_weights entries lack paper/candidate or reason: "
                    + ", ".join(sorted(bad)))
    return problems


def _v2_alignment_problems(ev: dict) -> list[str]:
    """Checks that apply only to ``genrec.alignment/2`` evidence.

    v1 evidence is deliberately exempt so every archived verdict keeps its
    historical meaning.  New evidence must name its adaptation level, disclose
    information loss for approximate adaptations, compare the four core
    optimisation parameters for both paper and code paths, and carry a scale
    audit that either shows balanced terms or records a structured review.
    """
    problems: list[str] = []
    adaptation = ev.get("adaptation") or {}
    level = adaptation.get("adaptation_level") or ev.get("adaptation_level")
    if not level:
        problems.append("v2 evidence lacks adaptation.adaptation_level")
    elif level not in ADAPTATION_LEVELS:
        problems.append(
            "unknown adaptation_level %r (expected one of %s)"
            % (level, ", ".join(ADAPTATION_LEVELS)))
    elif level == "approximate_adaptation":
        information_loss = adaptation.get("information_loss") or ev.get("information_loss")
        if not information_loss:
            problems.append("approximate_adaptation lacks information_loss")

    table = adaptation.get("parameter_alignment") or ev.get("parameter_alignment")
    problems.extend(_parameter_table_problems(table))

    scale = _scale_audit(ev)
    if scale is None:
        problems.append("v2 evidence lacks scale_audit")
        return problems
    losses = scale.get("losses")
    shares = scale.get("grad_norm_share")
    if not isinstance(losses, dict) or not losses:
        problems.append("scale_audit lacks losses")
    if not isinstance(shares, dict) or not shares:
        problems.append("scale_audit lacks grad_norm_share")
        return problems
    try:
        numeric_losses = {str(key): float(value) for key, value in losses.items()}
    except (TypeError, ValueError):
        problems.append("scale_audit losses must be numeric")
        return problems
    try:
        numeric_shares = {str(key): float(value) for key, value in shares.items()}
    except (TypeError, ValueError):
        problems.append("scale_audit grad_norm_share must be numeric")
        return problems

    loss_primary = {key: value for key, value in numeric_losses.items() if key in PRIMARY_LOSS_KEYS}
    loss_auxiliary = {key: value for key, value in numeric_losses.items() if key not in PRIMARY_LOSS_KEYS}
    if not loss_primary:
        problems.append(
            "scale_audit.losses lacks a primary loss key (one of %s)"
            % ", ".join(sorted(PRIMARY_LOSS_KEYS)))
    share_primary = {key: value for key, value in numeric_shares.items() if key in PRIMARY_LOSS_KEYS}
    share_auxiliary = {key: value for key, value in numeric_shares.items() if key not in PRIMARY_LOSS_KEYS}
    if not share_primary:
        problems.append(
            "scale_audit.grad_norm_share lacks a primary loss key (one of %s)"
            % ", ".join(sorted(PRIMARY_LOSS_KEYS)))

    dominated = False
    dominance_detail: list[str] = []
    if loss_primary and loss_auxiliary:
        primary_loss_name, primary_loss = max(loss_primary.items(), key=lambda item: item[1])
        auxiliary_loss_name, auxiliary_loss = max(loss_auxiliary.items(), key=lambda item: item[1])
        if primary_loss > 0 and auxiliary_loss / primary_loss > AUXILIARY_RATIO_LIMIT:
            dominated = True
            dominance_detail.append(
                "loss %s/loss %s = %.3g > %.3g"
                % (auxiliary_loss_name, primary_loss_name,
                   auxiliary_loss / primary_loss, AUXILIARY_RATIO_LIMIT))
        elif primary_loss <= 0 and auxiliary_loss > 0:
            dominated = True
            dominance_detail.append(
                "primary loss %s is not positive while %s = %.3g"
                % (primary_loss_name, auxiliary_loss_name, auxiliary_loss))
    if share_primary and share_auxiliary:
        auxiliary_share_name, auxiliary_share = max(
            share_auxiliary.items(), key=lambda item: item[1])
        primary_share = max(share_primary.values())
        if auxiliary_share > AUXILIARY_GRAD_SHARE_LIMIT:
            dominated = True
            dominance_detail.append(
                "grad share %s = %.3f > %.3f"
                % (auxiliary_share_name, auxiliary_share, AUXILIARY_GRAD_SHARE_LIMIT))
        elif primary_share > 0 and auxiliary_share / primary_share > AUXILIARY_RATIO_LIMIT:
            dominated = True
            dominance_detail.append(
                "grad share %s/%s = %.3g > %.3g"
                % (auxiliary_share_name, max(share_primary, key=share_primary.get),
                   auxiliary_share / primary_share, AUXILIARY_RATIO_LIMIT))
    if dominated:
        reviewed = (
            scale.get("normalization_checked") is True
            and str(scale.get("imbalance_note") or "").strip()
        )
        if not reviewed:
            problems.append(
                "scale_audit imbalance (%s); require normalization_checked=true and a "
                "non-empty imbalance_note describing the input/MSE comparison"
                % "; ".join(dominance_detail))
    return problems


def evidence_warnings(ev: dict) -> list[str]:
    """Non-blocking warnings attached to the audit output (v2 only)."""
    warnings: list[str] = []
    if ev.get("schema") != SCHEMA_V2:
        return warnings
    sentinel = _dynamics_sentinel(ev)
    if sentinel is None:
        warnings.append(
            "v2 evidence has no dynamics_sentinel; recommend a 50-100 epoch "
            "active-code/collision trend before the full run")
        return warnings
    epochs = sentinel.get("epochs")
    if not isinstance(epochs, int) or epochs < DYNAMICS_MIN_EPOCHS:
        warnings.append(
            "dynamics_sentinel covers %r epoch(s); recommend %d-100"
            % (epochs, DYNAMICS_MIN_EPOCHS))
    metrics = sentinel.get("metrics")
    if not isinstance(metrics, dict) or not metrics:
        warnings.append("dynamics_sentinel lacks metrics")
        return warnings
    collision = metrics.get("collision")
    if isinstance(collision, (int, float)) and collision > DYNAMICS_COLLISION_LIMIT:
        warnings.append(
            "dynamics_sentinel collision %.3f > %.2f: parameter/scale mismatch or "
            "codebook degeneration risk; diagnose before the full run"
            % (collision, DYNAMICS_COLLISION_LIMIT))
    keff = metrics.get("K_eff", metrics.get("k_eff"))
    if isinstance(keff, (int, float)) and keff <= DYNAMICS_KEFF_LIMIT:
        warnings.append(
            "dynamics_sentinel K_eff %.3f <= %.2f: codebook collapse/oversmoothing risk"
            % (keff, DYNAMICS_KEFF_LIMIT))
    return warnings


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
        if ev.get("schema") == SCHEMA_V2:
            problems = _v2_alignment_problems(ev)
            if problems:
                return "UNVERIFIED", "; ".join(problems)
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
            "warnings": evidence_warnings(chosen) if chosen else [],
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
        if group["warnings"]:
            print("   warnings: " + "; ".join(group["warnings"]))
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
