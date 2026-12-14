import hashlib
import json
import subprocess
from pathlib import Path

from tools.stage2_runtime import verify_receipts as V


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True)


def _fixture(tmp_path, duration=1.23, phantom=False, mismatch=False):
    repo = tmp_path
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "test")
    d = repo / "results/research/issueX"
    d.mkdir(parents=True)
    (d / "pytest_full.txt").write_text(f"1 passed in {duration}s\n")
    (d / "STATUS.json").write_text(json.dumps({"full_tests": {"passed": 1, "duration_s": duration}}))
    (d / "REPORT.md").write_text("1 passed")
    (d / "RUN_LOG.md").write_text("1 passed")
    target = d / "artifact.txt"
    target.write_text("ok")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    files = {"results/research/issueX/artifact.txt": digest}
    if phantom:
        files["results/research/issueX/ghost.log"] = digest
    if mismatch:
        files["results/research/issueX/artifact.txt"] = "0" * 64
    (d / "MODULE_CHECKS.json").write_text(json.dumps({"files": files}))
    (d / "source_hashes.txt").write_text("".join(f"{v}  {k}\n" for k, v in files.items()))
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "fixture")
    return d


def test_receipts_positive(tmp_path):
    d = _fixture(tmp_path)
    assert V.verify(d, tmp_path)["ok"]


def test_receipts_reject_phantom_and_mismatch(tmp_path):
    d = _fixture(tmp_path, phantom=True)
    assert not V.verify(d, tmp_path)["ok"]
    d2 = _fixture(tmp_path / "two", mismatch=True)
    assert not V.verify(d2, tmp_path / "two")["ok"]
