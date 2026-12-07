"""Issue #884: final release manifest and top-level artifact index (read-only)."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
OLD = REPO / "results/research/issue880/RELEASE_MANIFEST_V23.json"
AE = REPO / "results/research/issue883/AE_VERIFY_FINAL_REPORT.json"
SIGNOFF = REPO / "results/research/issue882/FINAL_SIGNOFF_V23.json"
CAMERA = REPO / "results/research/issue879/CAMERA_READY_CHECKLIST_V23.json"
INDEX = REPO / "results/research/issue859/FINAL_AUDIT_INDEX.json"
TABLES = REPO / "results/research/issue857/MAIN_TABLES.json"

MOTIF_TREES = [
    "stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq",
    "stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq",
    "stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq",
    "stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v23_rq",
    "stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq",
]
ORDER = [("wedge", "graphwedge"), ("m4", "graphm4"), ("m3", "graphm3"),
         ("recip", "graphrecip"), ("ffl", "graphffl")]
INCLUDE = {".py", ".tex", ".pdf", ".png", ".md", ".json"}
EXCLUDE_SUFFIX = {".aux", ".log", ".out", ".pyc"}
EXCLUDE_DIRS = {"__pycache__", ".pytest_cache"}
OLD_DIGEST = "b09723bb3402dc5e8f55312f2dc9edd0ecce6b1b800cb40107eb0155e624e01b"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_digest(entries: list[dict]) -> str:
    lines = "".join(f"{e['sha256']}  {e['path']}\n" for e in sorted(entries, key=lambda e: e["path"]))
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def issue_dirs() -> list[Path]:
    out = []
    for tree in sorted((REPO / "results/research").glob("issue*")):
        if tree.is_dir() and tree.name[5:].isdigit() and 855 <= int(tree.name[5:]) <= 883:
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
    old = json.loads(OLD.read_text())
    old_map = {e["path"]: e["sha256"] for e in old["entries"]}
    entries = [{"path": str(p.relative_to(REPO)), "bytes": p.stat().st_size, "sha256": sha256(p)}
               for p in release_files()]
    subset = [e for e in entries if e["path"] in old_map]
    subset_ok = (len(subset) == old["counts"]["files"] == 379
                 and all(e["sha256"] == old_map[e["path"]] for e in subset)
                 and tree_digest(subset) == OLD_DIGEST == old["release_tree_digest"])
    ae = json.loads(AE.read_text())
    signoff = json.loads(SIGNOFF.read_text())
    camera = json.loads(CAMERA.read_text())
    kinds = {}
    for e in entries:
        key = "motif_trees" if e["path"].startswith("stage2_RQ-VAE/") else e["path"].split("/")[2]
        kinds[key] = kinds.get(key, 0) + 1
    return {
        "schema": "genrec.issue884.release_manifest_final/1",
        "repo_sha": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                   check=True, capture_output=True, text=True).stdout.strip(),
        "scope": {"motif_trees": MOTIF_TREES, "issues": "855..883",
                  "include_suffixes": sorted(INCLUDE),
                  "exclude_suffixes": sorted(EXCLUDE_SUFFIX),
                  "exclude_dirs": sorted(EXCLUDE_DIRS)},
        "counts": {"files": len(entries), "bytes": sum(e["bytes"] for e in entries), "by_top": kinds},
        "final_release_tree_digest": tree_digest(entries),
        "previous_release": {"path": str(OLD.relative_to(REPO)), "files": old["counts"]["files"],
                             "release_tree_digest": OLD_DIGEST, "subset_consistent": subset_ok,
                             "subset_files": len(subset)},
        "upstream": {"ae_final_ready": bool(ae["ae_final_ready"]),
                     "final_signoff_pass": bool(signoff["final_signoff_pass"]),
                     "camera_ready": camera["verdict"] == "CAMERA_READY",
                     "ae_final_totals": ae["totals"]},
        "entries": entries,
    }


def main() -> None:
    payload = build()
    index = json.loads(INDEX.read_text())
    tables = json.loads(TABLES.read_text())
    (OUT / "RELEASE_MANIFEST_V23_FINAL.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# ARTIFACT_FINAL_INDEX — K_geo v23 final artifact index",
        "",
        f"Repo SHA `{payload['repo_sha']}`",
        "",
        "## Verifier and sign-off entry points",
        "",
        "| artifact | path | status |",
        "|---|---|---|",
        f"| AE final verification (16 suites, {payload['upstream']['ae_final_totals']['passed']}/{payload['upstream']['ae_final_totals']['tests']} passed) | `results/research/issue883/AE_VERIFY_FINAL_REPORT.json` | AE_FINAL_READY = {str(payload['upstream']['ae_final_ready']).lower()} |",
        f"| Final sign-off | `results/research/issue882/FINAL_SIGNOFF_V23.json` | FINAL_SIGNOFF_PASS = {str(payload['upstream']['final_signoff_pass']).lower()} |",
        f"| Release manifest (379 files) | `results/research/issue880/RELEASE_MANIFEST_V23.json` | digest `{OLD_DIGEST}` |",
        "| Artifact README | `results/research/issue878/README_V23_ARTIFACT.md` | one-command verification and materials map |",
        "| Final manifest (this index) | `results/research/issue884/RELEASE_MANIFEST_V23_FINAL.json` | "
        f"{payload['counts']['files']} files, digest `{payload['final_release_tree_digest']}` |",
        "",
        "## Five-motif final arms and R2",
        "",
        "| motif | arm | hits@10 | R2 |",
        "|---|---|---:|---|",
    ]
    for motif, key in ORDER:
        arm = index["arms"][key]
        lines.append(f"| {motif} | `stage2-RQ-VAE/{arm['arm']}` | {tables['arms'][key]['stage3']['hits']} | "
                     f"`r2:genrec/{arm['r2']}/` |")
    lines += ["", "## Final manifest", "",
              f"- files: **{payload['counts']['files']}**, bytes: **{payload['counts']['bytes']:,}**;",
              f"- final_release_tree_digest: `{payload['final_release_tree_digest']}`;",
              f"- #880 subset: {payload['previous_release']['subset_files']} files, digest "
              f"`{OLD_DIGEST}`, subset_consistent = {str(payload['previous_release']['subset_consistent']).lower()}.",
              "", "Scope: five K_geo v23 motif code trees + every paper/AE file under issue855..883 with "
              "suffixes `.py .tex .pdf .png .md .json`; caches and `.aux/.log/.out/.pyc` excluded."]
    (OUT / "ARTIFACT_FINAL_INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"files": payload["counts"]["files"], "bytes": payload["counts"]["bytes"],
                      "final_release_tree_digest": payload["final_release_tree_digest"],
                      "subset_consistent": payload["previous_release"]["subset_consistent"],
                      "upstream": payload["upstream"]}, indent=2))


if __name__ == "__main__":
    main()
