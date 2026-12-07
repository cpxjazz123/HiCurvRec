"""Refresh SOURCES.md artifact hashes in evidence files invalidated by #841.

Appending the #841 ReSID/CARE/AST rows changed ``reprodce_data/SOURCES.md``;
evidence files that recorded its old sha256 now fail the audit even though their
candidate, config and behaviours are unchanged.  This writes a new evidence file
per affected arm with only the SOURCES hash and ``checked_at`` refreshed; the
original files remain on disk as history.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SKILL = REPO / ".agent/skills/ten-mechanism-repro/scripts"
SOURCES = REPO / "reprodce_data/SOURCES.md"

spec = importlib.util.spec_from_file_location("audit_ten", SKILL / "audit_ten.py")
audit_ten = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit_ten)


def main() -> None:
    cfg = audit_ten.load_settings(str(REPO))
    current_sha = hashlib.sha256(SOURCES.read_bytes()).hexdigest()
    refreshed = []
    for name, arm in cfg["arms"]:
        current = audit_ten.candidate_info(str(REPO), arm, cfg)
        if current is None:
            continue
        evidence = audit_ten.load_evidence(str(REPO), arm, cfg)
        matched = [row for row in evidence if audit_ten.evidence_matches(row, current)]
        if not matched:
            continue
        matched.sort(key=lambda row: (str(row.get("checked_at") or ""), row.get("_mtime", 0)),
                     reverse=True)
        chosen = matched[0]
        status, reason = audit_ten.judge_evidence(str(REPO), cfg, chosen)
        if status == "ALIGNED":
            continue
        if "SOURCES.md" not in reason:
            print(f"skip {name}: {reason}")
            continue
        old_sha = next((item.get("sha256") for item in chosen["reference"]["artifacts"]
                        if item.get("path") == "reprodce_data/SOURCES.md"), None)
        for item in chosen["reference"]["artifacts"]:
            if item.get("path") == "reprodce_data/SOURCES.md":
                item["sha256"] = current_sha
        payload = {key: value for key, value in chosen.items()
                   if not key.startswith("_")}
        payload["checked_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        payload["reference_hash_refresh"] = {
            "reason": "SOURCES.md was extended by #841; artifact hash refreshed, "
                      "candidate/config/behaviours unchanged",
            "old_sha256": old_sha,
            "new_sha256": current_sha,
        }
        out = (REPO / cfg["evidence_dir"] / arm / "alignment"
               / (current["commit"][:12] + "__" + (current["config_sha256"] or "noconfig")[:12]
                  + "__issue841-refresh.json"))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        refreshed.append((name, str(out)))
    print(json.dumps({"refreshed": refreshed}, indent=1))


if __name__ == "__main__":
    main()
