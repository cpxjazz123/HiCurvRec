"""Issue #876: hash the v23 paper artifacts into ARTIFACT_CHECKLIST_V23 (read-only)."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent

MOTIF_TREES = [
    "stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq",
    "stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq",
    "stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq",
    "stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v23_rq",
    "stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq",
]
ISSUES = [
    ("issue855", "shared-operator verification (issue855)"),
    ("issue857", "final data package (issue857)"),
    ("issue858", "LaTeX four tables (issue858)"),
    ("issue859", "paper section draft and final audit index (issue859)"),
    ("issue860", "reproduction guide (issue860)"),
    ("issue861", "three-stage calibration audit (issue861)"),
    ("issue863", "29-item complete refutations (issue863)"),
    ("issue865", "overhead and zero-inference-parameter tables (issue865)"),
    ("issue868", "60-reference provenance (issue868)"),
    ("issue869", "27-row external comparison (issue869)"),
    ("issue870", "complete appendix document source (issue870)"),
    ("issue872", "plot data and executive summary (issue872)"),
    ("issue873", "four figures PDF+PNG, captions (issue873)"),
    ("issue875", "six-page paper with figures (issue875)"),
]
SUFFIXES = {".py", ".json", ".md", ".tex", ".pdf", ".png"}
ROLE = {".py": "code", ".json": "data", ".md": "doc", ".tex": "latex",
        ".pdf": "pdf", ".png": "figure"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def entries_for(root: Path, suffixes: set[str] | None) -> list[dict]:
    rows = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        if suffixes is not None and path.suffix not in suffixes:
            continue
        rel = str(path.relative_to(REPO))
        rows.append({"path": rel, "bytes": path.stat().st_size,
                     "sha256": sha256(path), "role": ROLE.get(path.suffix, "other")})
    return rows


def main() -> None:
    components = []
    components.append({
        "id": "motif_trees",
        "label": "K_geo v23 five-motif final code trees (wedge v22, m4 v20, m3 v23, recip v23, ffl v23)",
        "entries": [row for tree in MOTIF_TREES for row in entries_for(REPO / tree, None)],
    })
    for issue, label in ISSUES:
        components.append({"id": issue, "label": label,
                           "entries": entries_for(REPO / "results/research" / issue, SUFFIXES)})

    total_files = sum(len(c["entries"]) for c in components)
    total_bytes = sum(e["bytes"] for c in components for e in c["entries"])
    payload = {
        "schema": "genrec.issue876.artifact_checklist/1",
        "repo_sha": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                   check=True, capture_output=True, text=True).stdout.strip(),
        "generated_from": "current HEAD worktree",
        "components": components,
        "totals": {"files": total_files, "bytes": total_bytes},
    }
    (OUT / "ARTIFACT_CHECKLIST_V23.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# ARTIFACT_CHECKLIST_V23 — Artifact Evaluation checklist",
        "",
        f"Generated from repo SHA `{payload['repo_sha']}`: **{total_files} files**, "
        f"**{total_bytes:,} bytes**. Every entry was hashed from the worktree at that SHA; "
        "`test_artifact_checklist.py` re-verifies existence, non-emptiness, size and SHA-256.",
        "",
        "## Summary",
        "",
        "| component | files | bytes |",
        "|---|---:|---:|",
    ]
    for c in components:
        lines.append(f"| `{c['id']}` — {c['label']} | {len(c['entries'])} | "
                     f"{sum(e['bytes'] for e in c['entries']):,} |")
    lines += ["", "## Per-component manifest", ""]
    for c in components:
        lines += [f"### {c['id']} — {c['label']}", "",
                  "| path | bytes | sha256 | role |", "|---|---:|---|---|"]
        for e in c["entries"]:
            lines.append(f"| `{e['path']}` | {e['bytes']} | `{e['sha256']}` | {e['role']} |")
        lines.append("")
    (OUT / "ARTIFACT_CHECKLIST_V23.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"repo_sha": payload["repo_sha"], "files": total_files,
                      "bytes": total_bytes,
                      "components": {c["id"]: len(c["entries"]) for c in components}}, indent=2))


if __name__ == "__main__":
    main()
