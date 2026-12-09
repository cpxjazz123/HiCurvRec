"""Refresh the living SOURCES.md artifact hash in stale v2 alignment evidence.

Issue #958 appended rows 25-28 to reprodce_data/SOURCES.md, which is listed as
an artifact by eight earlier v2 evidence files. Their md/code artifacts and
reference ids are unchanged; only the registry hash needs to track the file.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
AUDIT = json.loads((REPO / "results/research/issue959/audit_ten.json").read_text())
TARGET = "reprodce_data/SOURCES.md"
CURRENT = hashlib.sha256((REPO / TARGET).read_bytes()).hexdigest()
changed = []
for entry in AUDIT:
    if entry["group_status"] != "UNVERIFIED":
        continue
    reason = entry["current"].get("reason", "")
    if TARGET not in reason:
        continue
    path = REPO / entry["current"]["evidence"]
    payload = json.loads(path.read_text())
    touched = False
    for artifact in payload.get("reference", {}).get("artifacts", []):
        if artifact.get("path") == TARGET and artifact.get("sha256") != CURRENT:
            changed.append({"file": str(path.relative_to(REPO)),
                            "old": artifact["sha256"], "new": CURRENT})
            artifact["sha256"] = CURRENT
            touched = True
    if touched:
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
out = REPO / "results/research/issue959/SOURCES_HASH_REFRESH.json"
out.write_text(json.dumps({"sha256": CURRENT, "files": changed}, indent=2) + "\n")
print(json.dumps({"refreshed": len(changed), "sha256": CURRENT[:12]}, indent=1))
