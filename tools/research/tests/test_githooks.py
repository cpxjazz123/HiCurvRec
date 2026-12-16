import subprocess
from pathlib import Path

import pytest

from tools.research import local_gates as L

REPO = Path(__file__).resolve().parents[3]


def _git_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "t"], check=True)
    return repo


def test_hooks_exist_and_invoke_local_gates():
    for name in ("pre-commit", "pre-push"):
        text = (REPO / ".githooks" / name).read_text()
        assert "tools/research/local_gates.py" in text
        assert "core.hooksPath" not in text  # the runner owns the check


def test_missing_hooks_path_fails_closed_with_fix_command(tmp_path):
    repo = _git_repo(tmp_path)
    with pytest.raises(L.GateError, match="core.hooksPath .githooks"):
        L.require_hooks_path(repo)
    (repo / ".githooks").mkdir()
    (repo / ".githooks/pre-commit").write_text("#!/bin/sh\n")
    subprocess.run(["git", "-C", str(repo), "config", "core.hooksPath", ".githooks"], check=True)
    L.require_hooks_path(repo)


def test_changed_receipts_and_candidates_are_extracted():
    paths = ["results/research/issue1192/STATUS.json",
             "stage2_RQ-VAE/TIGER_2018_graphm4_bffallback_rq/train_rqvae.py",
             "tools/research/local_gates.py"]
    assert L.receipts_from(paths) == ["results/research/issue1192"]
    assert L.candidates_from(paths) == ["stage2_RQ-VAE/TIGER_2018_graphm4_bffallback_rq"]


def test_stage2_results_paths_are_not_candidate_trees():
    paths = ["results/stage2_RQ-VAE/TIGER_2018_base_rq/stage2_metrics/record.json",
             "results/stage2_RQ-VAE/reproduce/TIGER_2018_cost3_rq/item_sids.json"]
    assert L.candidates_from(paths) == []



def test_no_host_asset_gate_rejects_missing_skipif(tmp_path):
    repo = _git_repo(tmp_path)
    tree = repo / "stage2_RQ-VAE/fake"
    (tree / "tests").mkdir(parents=True)
    (tree / "tests/test_needs_asset.py").write_text(
        "from pathlib import Path\n"
        "ROOT = Path(__file__).resolve().parents[2]\n"
        "def test_needs_asset():\n"
        "    assert (ROOT / 'assets').is_dir()\n")
    with pytest.raises(L.GateError, match="host-asset skipif"):
        L.run_no_host_assets(repo, ["stage2_RQ-VAE/fake"])


def test_no_host_asset_gate_accepts_skipif(tmp_path):
    repo = _git_repo(tmp_path)
    tree = repo / "stage2_RQ-VAE/fake"
    (tree / "tests").mkdir(parents=True)
    (tree / "tests/test_skips.py").write_text(
        "from pathlib import Path\n"
        "import pytest\n"
        "ROOT = Path(__file__).resolve().parents[2]\n"
        "pytestmark = pytest.mark.skipif(not (ROOT / 'assets').is_dir(), reason='no assets')\n"
        "def test_skips():\n"
        "    assert True\n")
    L.run_no_host_assets(repo, ["stage2_RQ-VAE/fake"])


def test_gate_runner_rejects_phantom_receipt_path(tmp_path):
    repo = _git_repo(tmp_path)
    (repo / ".githooks").mkdir()
    (repo / ".githooks/pre-commit").write_text("#!/bin/sh\n")
    subprocess.run(["git", "-C", str(repo), "config", "core.hooksPath", ".githooks"], check=True)
    receipt = repo / "results/research/issue1199"
    receipt.mkdir(parents=True)
    (receipt / "pytest_full.txt").write_text("4 passed in 0.12s\n")
    (receipt / "STATUS.json").write_text('{"full_tests": {"passed": 4, "failed": 0, "duration_s": 0.12}}')
    (receipt / "REPORT.md").write_text("4 passed in 0.12s\n")
    (receipt / "RUN_LOG.md").write_text("4 passed in 0.12s\n")
    (receipt / "MODULE_CHECKS.json").write_text(
        '{"files": {"results/research/issue1199/phantom.txt": "deadbeef"}}')
    (receipt / "source_hashes.txt").write_text(
        "deadbeef  results/research/issue1199/phantom.txt\n")
    subprocess.run(["git", "-C", str(repo), "add", str(receipt)], check=True)
    with pytest.raises(L.GateError, match="receipt verification failed"):
        L.run_gates(repo, mode="pre-commit", run_tests=False)
