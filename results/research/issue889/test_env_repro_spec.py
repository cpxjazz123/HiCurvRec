"""Issue #889: environment spec vs AST imports, versions, LaTeX and zero tamper."""
import ast
import hashlib
import importlib.metadata
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
P = lambda rel: REPO / rel
DATA = json.loads((OUT / "ENV_REPRO_SPEC_V23.json").read_text())
MANIFEST = json.loads(P("results/research/issue884/RELEASE_MANIFEST_V23_FINAL.json").read_text())
PDF = P("results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf")
SPEC_TEXT = (OUT / "ENV_REPRO_SPEC_V23.json").read_text()
PLAYBOOK_TEXT = (OUT / "REPRO_PLAYBOOK_V23.md").read_text()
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


def test_spec_ready_and_selfcheck():
    assert DATA["schema"] == "genrec.issue889.env_repro_spec/1"
    assert DATA["env_spec_ready"] is True
    sc = DATA["issue888_selfcheck"]
    assert sc["exit_code"] == 0 and sc["passed_4"] is True
    assert DATA["invariants"]["match"] is True
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q",
                           "results/research/issue888/test_badge_evaluation.py"],
                          cwd=REPO, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0 and "4 passed" in proc.stdout


def test_ast_imports_match_spec():
    training = sorted(p for t in MOTIFS for p in (REPO / t).rglob("*.py")
                      if "__pycache__" not in p.parts)
    issue_files = sorted(p for n in range(855, 889)
                         for p in (REPO / f"results/research/issue{n}").rglob("*.py")
                         if "__pycache__" not in p.parts)
    test_files = [p for p in issue_files if p.name.startswith("test_")]
    script_files = [p for p in issue_files if not p.name.startswith("test_")]
    expected = {}
    for role, paths in (("training", training), ("test_scripts", test_files),
                        ("reproduction_scripts", script_files)):
        for path in paths:
            expected[str(path.relative_to(REPO))] = (role, imports_of(path))
    listed = {f["path"]: (f["role"], f["imports"]) for f in DATA["files"]}
    assert listed == expected
    assert DATA["file_counts"] == {"training": len(training), "test_scripts": len(test_files),
                                   "reproduction_scripts": len(script_files)}
    for role in ("training", "test_scripts", "reproduction_scripts"):
        roots = {r for p, (r0, imps) in expected.items() if r0 == role for r in imps}
        deps = DATA["dependencies"][role]
        assert deps == {"stdlib": sorted(r for r in roots if classify(r) == "stdlib"),
                        "third_party": sorted(r for r in roots if classify(r) == "third_party"),
                        "local": sorted(r for r in roots if classify(r) == "local")}


def test_versions_and_cli_tools():
    for module, record in DATA["third_party_versions"].items():
        dist = DISTRIBUTIONS.get(module, module)
        try:
            version = importlib.metadata.version(dist)
            assert record == {"distribution": dist, "version": version, "installed": True}
        except importlib.metadata.PackageNotFoundError:
            assert record == {"distribution": dist, "version": None, "installed": False}
    tools = DATA["cli_tools"]
    assert tools["python"] == sys.version.split()[0]
    assert tools["git"] == subprocess.run(["git", "--version"], capture_output=True, text=True).stdout.strip()
    assert tools["pdflatex"] == subprocess.run(["pdflatex", "--version"], capture_output=True,
                                               text=True).stdout.strip().splitlines()[0]
    assert tools["pytest"].startswith("pytest ")


def test_latex_and_clean_text():
    paths = [p for n in range(855, 889) for p in (REPO / f"results/research/issue{n}").rglob("*.tex")
             if ".pytest_cache" not in p.parts]
    packages, classes = set(), set()
    for path in paths:
        text = path.read_text(errors="replace")
        for match in re.finditer(r"\\usepackage(?:\[[^\]]*\])?\{([^}]+)\}", text):
            packages.update(x.strip() for x in match.group(1).split(",") if x.strip())
        classes.update(re.findall(r"\\documentclass(?:\[[^\]]*\])?\{([^}]+)\}", text))
    assert DATA["latex"]["packages"] == sorted(packages)
    assert DATA["latex"]["document_classes"] == sorted(classes)
    assert DATA["latex"]["papers_root_present"] is False
    for text in (SPEC_TEXT, PLAYBOOK_TEXT):
        for line in text.splitlines():
            assert not ABS.search(line)
            assert not any(p.search(line) for p in SECRETS)
            assert not PRIVATE_IP.search(line)


def test_invariants_and_zero_tamper():
    inv = DATA["invariants"]
    assert inv["pdf_sha256"] == hashlib.sha256(PDF.read_bytes()).hexdigest() == \
        "4c129a50779fcd4d764d42d130b8aa2e156c7cb3f89d2d0c8badbc104b9cc8d3"
    hashes = {e["path"]: hashlib.sha256((REPO / e["path"]).read_bytes()).hexdigest()
              for e in MANIFEST["entries"]}
    assert hashlib.sha256("".join(f"{hashes[p]}  {p}\n" for p in sorted(hashes)).encode()).hexdigest() == \
        inv["final_release_tree_digest"] == "6bc8d2852f65143a5c73780d497c52671d2ec57a217cc8b633ad100f80159543"
    spec = importlib.util.spec_from_file_location(
        "verify_release_tarball_final", P("results/research/issue885/verify_release_tarball_final.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert hashlib.sha256(mod.build_archive(MANIFEST)).hexdigest() == inv["archive_sha256"] == \
        "84a396265cabcc5ae82b09ba54d25fa57a747eb5935028451ca933c9ea294f91"
    assert DATA["tamper"]["changed_paths"] == []
