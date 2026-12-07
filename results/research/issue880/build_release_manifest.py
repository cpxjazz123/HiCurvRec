"""Issue #880: deterministic, cache-free release manifest (read-only)."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
AE = REPO / "results/research/issue877/AE_VERIFY_REPORT.json"
CAMERA = REPO / "results/research/issue879/CAMERA_READY_CHECKLIST_V23.json"

MOTIF_TREES = [
    "stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq",
    "stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq",
    "stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq",
    "stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v23_rq",
    "stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq",
]
INCLUDE = {".py", ".tex", ".pdf", ".png", ".md", ".json"}
EXCLUDE_SUFFIX = {".aux", ".log", ".out", ".pyc"}
EXCLUDE_DIRS = {"__pycache__", ".pytest_cache"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def issue_dirs() -> list[Path]:
    out = []
    for tree in sorted((REPO / "results/research").glob("issue*")):
        if tree.is_dir() and tree.name[5:].isdigit() and 855 <= int(tree.name[5:]) <= 879:
            out.append(tree)
    return out


def release_files() -> list[Path]:
    paths = []
    for tree in MOTIF_TREES:
        paths += [p for p in (REPO / tree).rglob("*") if p.is_file()]
    for tree in issue_dirs():
        paths += [p for p in tree.rglob("*") if p.is_file()]
    seen = {}
    for path in paths:
        if EXCLUDE_DIRS & set(path.parts) or path.suffix in EXCLUDE_SUFFIX:
            continue
        if path.suffix not in INCLUDE:
            continue
        seen[str(path.relative_to(REPO))] = path
    return [seen[k] for k in sorted(seen)]


def build() -> dict:
    entries = []
    for path in release_files():
        entries.append({"path": str(path.relative_to(REPO)), "bytes": path.stat().st_size,
                        "sha256": sha256(path)})
    lines = "".join(f"{e['sha256']}  {e['path']}\n" for e in entries)
    digest = hashlib.sha256(lines.encode("utf-8")).hexdigest()
    ae = json.loads(AE.read_text())
    camera = json.loads(CAMERA.read_text())
    kinds = {}
    for e in entries:
        kind = e["path"].split("/")[0] if e["path"].startswith("stage2_RQ-VAE/") else e["path"].split("/")[2]
        kinds[kind] = kinds.get(kind, 0) + 1
    return {
        "schema": "genrec.issue880.release_manifest/1",
        "repo_sha": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                   check=True, capture_output=True, text=True).stdout.strip(),
        "scope": {"motif_trees": MOTIF_TREES,
                  "issues": "855..879",
                  "include_suffixes": sorted(INCLUDE),
                  "exclude_suffixes": sorted(EXCLUDE_SUFFIX),
                  "exclude_dirs": sorted(EXCLUDE_DIRS)},
        "counts": {"files": len(entries), "bytes": sum(e["bytes"] for e in entries), "by_top": kinds},
        "release_tree_digest": digest,
        "upstream": {"ae_ready": bool(ae["ae_ready"]), "camera_ready": camera["verdict"] == "CAMERA_READY"},
        "entries": entries,
    }


def main() -> None:
    payload = build()
    (OUT / "RELEASE_MANIFEST_V23.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# RELEASE_MANIFEST_V23 — clean paper and AE release index",
        "",
        f"Repo SHA `{payload['repo_sha']}` · **{payload['counts']['files']} files** · "
        f"{payload['counts']['bytes']:,} bytes",
        "",
        f"**release_tree_digest = `{payload['release_tree_digest']}`** "
        "(SHA-256 over the lexicographically sorted `<sha256>  <path>` lines).",
        "",
        f"Upstream status: AE_READY = {str(payload['upstream']['ae_ready']).lower()}, "
        f"CAMERA_READY = {str(payload['upstream']['camera_ready']).lower()}.",
        "",
        "Scope: the five K_geo v23 motif code trees and every paper/AE file under issue855..879 with "
        "suffixes `.py .tex .pdf .png .md .json`; `__pycache__`/`.pytest_cache` and compile "
        "intermediates (`.aux .log .out .pyc`) are excluded.",
        "",
        "## Counts",
        "",
        "| top-level group | files |",
        "|---|---:|",
    ]
    for key in sorted(payload["counts"]["by_top"]):
        lines.append(f"| `{key}` | {payload['counts']['by_top'][key]} |")
    lines += ["", "## Files", "", "| path | bytes | sha256 |", "|---|---:|---|"]
    for e in payload["entries"]:
        lines.append(f"| `{e['path']}` | {e['bytes']} | `{e['sha256']}` |")
    (OUT / "RELEASE_MANIFEST_V23.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"repo_sha": payload["repo_sha"], "files": payload["counts"]["files"],
                      "bytes": payload["counts"]["bytes"],
                      "release_tree_digest": payload["release_tree_digest"],
                      "upstream": payload["upstream"]}, indent=2))


if __name__ == "__main__":
    main()
