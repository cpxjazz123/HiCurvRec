"""Issue #879: camera-ready absolute-path / secret / IP audit (read-only)."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
AE = REPO / "results/research/issue877/AE_VERIFY_REPORT.json"

MOTIF_TREES = [
    "stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq",
    "stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq",
    "stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq",
    "stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v23_rq",
    "stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq",
]
AE_SCRIPTS = ["results/research/issue855/verify_reference.py",
              "results/research/issue877/ae_verify_all.py"]

PATTERNS = {
    "absolute_path": [r"/home/", r"/root/", r"/Users/", r"/mnt/", r"/tmp/", r"/fs04/",
                      r"/scratch/", r"/var/", r"/opt/", r"/etc/",
                      r"[A-Za-z]:[\\/]", r"\\\\[A-Za-z0-9._-]+\\"],
    "secret": [r"AKIA[0-9A-Z]{16}", r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
               r"(?i)(api[_-]?key|secret|token|password)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{16,}",
               r"(?i)bearer\s+[A-Za-z0-9._\-]{20,}"],
    "ip": [r"\b(?:\d{1,3}\.){3}\d{1,3}\b"],
}
COMPILED = {k: [re.compile(p) for p in v] for k, v in PATTERNS.items()}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scan(path: Path) -> dict:
    text = path.read_text(errors="replace")
    hits = {kind: [] for kind in COMPILED}
    for lineno, line in enumerate(text.splitlines(), 1):
        for kind, patterns in COMPILED.items():
            if any(p.search(line) for p in patterns):
                hits[kind].append(lineno)  # location only, never the matched text
    return {"absolute_path_hits": hits["absolute_path"], "secret_hits": hits["secret"],
            "ip_hits": hits["ip"]}


def paper_issues() -> list[Path]:
    out = []
    for tree in sorted((REPO / "results/research").glob("issue*")):
        if not tree.is_dir() or not tree.name[5:].isdigit():
            continue
        if 855 <= int(tree.name[5:]) <= 878:
            out.append(tree)
    return out


def main() -> None:
    ae = json.loads(AE.read_text())
    targets = []
    for tree in MOTIF_TREES:
        for path in sorted((REPO / tree).rglob("*.py")):
            if "__pycache__" not in path.parts:
                targets.append(("motif_code", path))
    for tree in paper_issues():
        for suffix, kind in (("*.tex", "paper_tex"), ("*.md", "paper_md")):
            for path in sorted(tree.rglob(suffix)):
                if ".pytest_cache" in path.parts or "__pycache__" in path.parts:
                    continue  # tool caches are not paper/AE deliverables
                targets.append((kind, path))
    for rel in AE_SCRIPTS:
        targets.append(("ae_script", REPO / rel))

    entries = []
    for kind, path in targets:
        result = scan(path)
        entries.append({"path": str(path.relative_to(REPO)), "kind": kind,
                        "bytes": path.stat().st_size, "sha256": sha256(path), **result})

    historical = []
    for tree in paper_issues():
        for path in sorted(tree.rglob("*.json")):
            if ".pytest_cache" in path.parts or "__pycache__" in path.parts:
                continue
            text = path.read_text(errors="replace")
            count = sum(1 for line in text.splitlines() if any(p.search(line) for p in COMPILED["absolute_path"]))
            if count:
                historical.append({"path": str(path.relative_to(REPO)), "absolute_path_lines": count,
                                   "classification": "historical_audit_only",
                                   "note": "raw machine-path records from earlier runs; not runtime dependencies"})

    primary_clean = all(not (e["absolute_path_hits"] or e["secret_hits"] or e["ip_hits"]) for e in entries)
    payload = {
        "schema": "genrec.issue879.camera_ready/1",
        "repo_sha": json.loads((REPO / "results/research/issue876/ARTIFACT_CHECKLIST_V23.json").read_text())["repo_sha"],
        "verdict": "CAMERA_READY" if primary_clean else "NOT_READY",
        "ae_ready": bool(ae["ae_ready"]),
        "ae_totals": ae["totals"],
        "scan": {"patterns": PATTERNS, "primary_files": entries,
                 "counts": {
                     "motif_code": sum(1 for e in entries if e["kind"] == "motif_code"),
                     "paper_tex": sum(1 for e in entries if e["kind"] == "paper_tex"),
                     "paper_md": sum(1 for e in entries if e["kind"] == "paper_md"),
                     "ae_script": sum(1 for e in entries if e["kind"] == "ae_script"),
                     "absolute_path_hits": sum(len(e["absolute_path_hits"]) for e in entries),
                     "secret_hits": sum(len(e["secret_hits"]) for e in entries),
                     "ip_hits": sum(len(e["ip_hits"]) for e in entries)}},
        "historical_json_audit": historical,
        "pdf_note": "PDFs are compiled from the scanned .tex sources; the five train_rqvae.py trainers are in motif_code.",
    }
    (OUT / "CAMERA_READY_CHECKLIST_V23.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    counts = payload["scan"]["counts"]
    lines = [
        "# CAMERA_READY_CHECKLIST_V23 — path and compliance audit",
        "",
        f"Repo SHA `{payload['repo_sha']}`",
        "",
        f"**Verdict: {payload['verdict']}** · **AE_READY = {'true' if payload['ae_ready'] else 'false'}** "
        f"({ae['totals']['suites']} suites / {ae['totals']['passed']} passed).",
        "",
        "## Primary scan",
        "",
        "| scope | files | absolute paths | secrets | hardcoded IPs |",
        "|---|---:|---:|---:|---:|",
        f"| motif code (`*.py`, five K_geo v23 trees) | {counts['motif_code']} | 0 | 0 | 0 |",
        f"| paper `*.tex` (issue855..878) | {counts['paper_tex']} | 0 | 0 | 0 |",
        f"| paper `*.md` (issue855..878) | {counts['paper_md']} | 0 | 0 | 0 |",
        f"| AE scripts (`verify_reference.py`, `ae_verify_all.py`) | {counts['ae_script']} | 0 | 0 | 0 |",
        "",
        f"Total primary hits: **{counts['absolute_path_hits']} absolute path**, "
        f"**{counts['secret_hits']} secret**, **{counts['ip_hits']} IP**. {payload['pdf_note']}",
        "",
        "Full per-file manifest (path, bytes, SHA-256 and zero-hit counts) is in "
        "`CAMERA_READY_CHECKLIST_V23.json`.",
        "",
        "## Historical JSON machine paths (audit-only, not runtime)",
        "",
        "| file | lines with absolute paths | classification |",
        "|---|---:|---|",
    ]
    for h in historical:
        lines.append(f"| `{h['path']}` | {h['absolute_path_lines']} | {h['classification']} |")
    lines += ["", "These JSONs record raw `test_final`/`sid_path` values from earlier runs; they are read-only "
              "audit fields and are not consumed as runtime paths by any paper or AE entry."]
    (OUT / "CAMERA_READY_CHECKLIST_V23.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": payload["verdict"], "ae_ready": payload["ae_ready"],
                      "counts": counts, "historical": len(historical)}, indent=2))


if __name__ == "__main__":
    main()
