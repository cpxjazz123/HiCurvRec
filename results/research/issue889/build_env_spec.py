"""Issue #889: AST/import environment spec and reproduction playbook (read-only)."""
from __future__ import annotations

import ast
import hashlib
import importlib.metadata
import importlib.util
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
PDF = REPO / "results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf"
MANIFEST = REPO / "results/research/issue884/RELEASE_MANIFEST_V23_FINAL.json"
BADGES = REPO / "results/research/issue888/AE_BADGE_EVALUATION_V23.json"
PDF_SHA = "4c129a50779fcd4d764d42d130b8aa2e156c7cb3f89d2d0c8badbc104b9cc8d3"
TREE_DIGEST = "6bc8d2852f65143a5c73780d497c52671d2ec57a217cc8b633ad100f80159543"
ARCHIVE_SHA = "84a396265cabcc5ae82b09ba54d25fa57a747eb5935028451ca933c9ea294f91"
MOTIFS = [
    "stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq",
    "stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq",
    "stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq",
    "stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v23_rq",
    "stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq",
]
THIRD_PARTY = {"torch", "numpy", "scipy", "sklearn", "pandas", "pytest", "matplotlib",
               "pyarrow", "yaml", "tqdm", "seaborn", "PIL", "networkx", "sympy", "numba", "jax"}
DISTRIBUTIONS = {"torch": "torch", "numpy": "numpy", "scipy": "scipy", "sklearn": "scikit-learn",
                 "pandas": "pandas", "pytest": "pytest", "matplotlib": "matplotlib",
                 "pyarrow": "pyarrow", "yaml": "PyYAML", "tqdm": "tqdm"}
ABS = re.compile(r"/(?:home|root|Users|mnt|tmp|fs04|scratch|var|opt|etc)/[A-Za-z0-9._-]+")
SECRETS = [re.compile(p) for p in (
    r"AKIA[0-9A-Z]{16}", r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    r"(?i)(api[_-]?key|secret|token|password)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{16,}")]
PRIVATE_IP = re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|"
                        r"172\.(?:1[6-9]|2[0-9]|3[01])\.\d{1,3}\.\d{1,3})\b")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def issue_py_files() -> list[Path]:
    out = []
    for n in range(855, 889):
        root = REPO / f"results/research/issue{n}"
        if root.is_dir():
            out += [p for p in root.rglob("*.py") if "__pycache__" not in p.parts]
    return sorted(out)


def latex_files() -> list[Path]:
    out = []
    for n in range(855, 889):
        root = REPO / f"results/research/issue{n}"
        if root.is_dir():
            out += [p for p in root.rglob("*.tex") if ".pytest_cache" not in p.parts]
    return sorted(out)


def imports_of(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(errors="replace"), filename=str(path))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
    return sorted(roots)


def classify(root: str) -> str:
    if root in sys.stdlib_module_names:
        return "stdlib"
    if root in THIRD_PARTY:
        return "third_party"
    return "local"


def tamper_snapshot() -> dict[str, str]:
    out = {}
    for n in range(855, 889):
        root = REPO / f"results/research/issue{n}"
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts or ".pytest_cache" in path.parts:
                continue
            out[str(path.relative_to(REPO))] = sha256(path.read_bytes())
    return out


def tool_version(cmd: list[str], line: int = 0) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    text = (proc.stdout or proc.stderr).strip().splitlines()
    return text[line] if text else "unavailable"


def main() -> int:
    before = tamper_snapshot()
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q",
                           "results/research/issue888/test_badge_evaluation.py"],
                          cwd=REPO, capture_output=True, text=True, timeout=600)
    selfcheck = {"exit_code": proc.returncode, "passed_4": "4 passed" in proc.stdout,
                 "output_tail": proc.stdout.strip().splitlines()[-3:]}
    badges = json.loads(BADGES.read_text())
    manifest = json.loads(MANIFEST.read_text())
    hashes = {e["path"]: sha256((REPO / e["path"]).read_bytes()) for e in manifest["entries"]}
    digest = sha256("".join(f"{hashes[p]}  {p}\n" for p in sorted(hashes)).encode())
    spec = importlib.util.spec_from_file_location(
        "verify_release_tarball_final", REPO / "results/research/issue885/verify_release_tarball_final.py")
    tmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tmod)
    invariants = {"pdf_sha256": sha256(PDF.read_bytes()), "final_release_tree_digest": digest,
                  "archive_sha256": sha256(tmod.build_archive(manifest)),
                  "release_files": len(hashes),
                  "match": digest == TREE_DIGEST and sha256(PDF.read_bytes()) == PDF_SHA
                           and len(hashes) == 422 and badges["ae_badges_ready"] is True}

    files = []
    roles = {"training": [Path(REPO / t) / p for t in MOTIFS for p in []]}
    training = []
    for tree in MOTIFS:
        training += [p for p in (REPO / tree).rglob("*.py") if "__pycache__" not in p.parts]
    training = sorted(training)
    test_files = [p for p in issue_py_files() if p.name.startswith("test_")]
    script_files = [p for p in issue_py_files() if not p.name.startswith("test_")]
    for role, paths in (("training", training), ("test_scripts", test_files),
                        ("reproduction_scripts", script_files)):
        for path in paths:
            roots = imports_of(path)
            files.append({"path": str(path.relative_to(REPO)), "role": role,
                          "imports": roots,
                          "third_party": [r for r in roots if classify(r) == "third_party"]})

    def deps(role: str) -> dict:
        roots = {r for f in files if f["role"] == role for r in f["imports"]}
        return {"stdlib": sorted(r for r in roots if classify(r) == "stdlib"),
                "third_party": sorted(r for r in roots if classify(r) == "third_party"),
                "local": sorted(r for r in roots if classify(r) == "local")}

    third_party = sorted({r for f in files for r in f["third_party"]})
    versions = {}
    for module in third_party:
        dist = DISTRIBUTIONS.get(module, module)
        try:
            versions[module] = {"distribution": dist, "version": importlib.metadata.version(dist),
                                "installed": True}
        except importlib.metadata.PackageNotFoundError:
            versions[module] = {"distribution": dist, "version": None, "installed": False}

    tex_paths = latex_files()
    packages, classes = set(), set()
    for path in tex_paths:
        text = path.read_text(errors="replace")
        for match in re.finditer(r"\\usepackage(?:\[[^\]]*\])?\{([^}]+)\}", text):
            packages.update(p.strip() for p in match.group(1).split(",") if p.strip())
        classes.update(re.findall(r"\\documentclass(?:\[[^\]]*\])?\{([^}]+)\}", text))
    latex = {"papers_root_present": (REPO / "papers").is_dir(),
             "scope": "results/research/issue855..888/**/*.tex",
             "files": [str(p.relative_to(REPO)) for p in tex_paths],
             "document_classes": sorted(classes), "packages": sorted(packages)}

    after = tamper_snapshot()
    changed = sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))
    tools = {"python": sys.version.split()[0],
             "pytest": tool_version([sys.executable, "-m", "pytest", "--version"]),
             "pdflatex": tool_version(["pdflatex", "--version"]),
             "git": tool_version(["git", "--version"])}
    payload = {
        "schema": "genrec.issue889.env_repro_spec/1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "repo_sha": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                   check=True, capture_output=True, text=True).stdout.strip(),
        "issue888_selfcheck": selfcheck,
        "invariants": invariants,
        "interpreter": {"verification_python": sys.version.split()[0],
                        "training_interpreters": ["genrec_env (python3.10)", "genrec_env_v2 (python3.9)"]},
        "dependencies": {role: deps(role) for role in ("training", "test_scripts", "reproduction_scripts")},
        "third_party_versions": versions,
        "cli_tools": tools,
        "latex": latex,
        "files": files,
        "file_counts": {"training": len(training), "test_scripts": len(test_files),
                        "reproduction_scripts": len(script_files)},
        "tamper": {"files_snapshotted": len(before), "changed_paths": changed},
        "env_spec_ready": None,  # set below
    }
    dirty = [t for t in (json.dumps({k: v for k, v in payload.items() if k != "env_spec_ready"}, indent=2),)
             if ABS.search(t) or any(p.search(t) for p in SECRETS) or PRIVATE_IP.search(t)]
    ready = (selfcheck["exit_code"] == 0 and selfcheck["passed_4"] and invariants["match"]
             and changed == [] and not dirty and all(deps(r)["third_party"] for r in
                                                     ("training", "test_scripts", "reproduction_scripts")))
    payload["env_spec_ready"] = bool(ready)
    json_text = json.dumps(payload, indent=2) + "\n"
    (OUT / "ENV_REPRO_SPEC_V23.json").write_text(json_text, encoding="utf-8")

    lines = [
        "# REPRO_PLAYBOOK_V23 — read-only reproduction environment",
        "",
        f"Repo SHA `{payload['repo_sha']}` · generated {payload['generated_at']}",
        "",
        "## 1. Quick read-only verification",
        "",
        "```bash",
        "python3 -m pytest -q results/research/issue888/test_badge_evaluation.py   # 4 passed",
        "python3 results/research/issue886/final_closure.py                        # 19 suites, 75/75",
        "python3 -m pytest -q results/research/issue889/test_env_repro_spec.py     # this spec",
        "```",
        "",
        "## 2. Interpreter",
        "",
        f"- verification: Python {sys.version.split()[0]} with pytest and PyYAML;",
        "- training (not needed for read-only checks): `genrec_env` (Python 3.10) or "
        "`genrec_env_v2` (Python 3.9), as recorded in the project rules.",
        "",
        "## 3. Dependencies by scope",
        "",
        "| scope | third-party imports |",
        "|---|---|",
    ]
    for role in ("training", "test_scripts", "reproduction_scripts"):
        lines.append(f"| {role} | " + ", ".join(f"`{r}`" for r in deps(role)["third_party"]) + " |")
    lines += ["", "| module | distribution | version | installed |", "|---|---|---|---|"]
    for module in third_party:
        v = versions[module]
        lines.append(f"| `{module}` | {v['distribution']} | {v['version'] or 'not installed'} | {v['installed']} |")
    lines += ["", "## 4. CLI tools", ""]
    for name, version in tools.items():
        lines.append(f"- {name}: {version}")
    lines += ["", "## 5. LaTeX sources", "",
              f"- `papers/` root present: {latex['papers_root_present']} "
              "(the repository keeps the paper sources under `results/research/issue855..888`);",
              f"- scanned .tex files: {len(latex['files'])}; document classes: "
              + ", ".join(f"`{c}`" for c in latex["document_classes"]) + ";",
              "- packages: " + ", ".join(f"`{p}`" for p in latex["packages"]) + ".",
              "", "## 6. Integrity", "",
              f"- issue888 self-test: {selfcheck['passed_4']} (exit {selfcheck['exit_code']});",
              f"- invariants: PDF `{invariants['pdf_sha256']}`, 422-file digest "
              f"`{invariants['final_release_tree_digest']}`, archive `{invariants['archive_sha256']}`, "
              f"match = {str(invariants['match']).lower()};",
              f"- issue855..888 snapshot: {len(before)} files, changed = {changed}."]
    md_text = "\n".join(lines) + "\n"
    (OUT / "REPRO_PLAYBOOK_V23.md").write_text(md_text, encoding="utf-8")

    dirty = [name for name, t in (("json", json_text), ("md", md_text))
             if ABS.search(t) or any(p.search(t) for p in SECRETS) or PRIVATE_IP.search(t)]
    print(json.dumps({"env_spec_ready": ready, "third_party": third_party,
                      "file_counts": payload["file_counts"], "latex_packages": latex["packages"],
                      "changed_paths": changed, "dirty_texts": dirty}, indent=2))
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
