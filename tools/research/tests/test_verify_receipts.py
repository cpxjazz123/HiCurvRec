"""Issue #1191: receipt verifier positive and negative branches."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.research.verify_receipts import ReceiptError, verify_receipts  # noqa: E402


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _receipt(tmp_path):
    repo = tmp_path / "repo"
    receipt = repo / "results/research/issue_test"
    receipt.mkdir(parents=True)
    log = receipt / "pytest_full.txt"
    log.write_text("command: pytest\n.... 4 passed in 0.12s\n", encoding="utf-8")
    (receipt / "STATUS.json").write_text(json.dumps({
        "full_tests": {"passed": 4, "failed": 0, "duration_s": 0.12}
    }), encoding="utf-8")
    for name in ("REPORT.md", "RUN_LOG.md"):
        (receipt / name).write_text("4 passed in 0.12s\n", encoding="utf-8")
    files = {}
    for path in (log, receipt / "STATUS.json", receipt / "REPORT.md", receipt / "RUN_LOG.md"):
        files[str(path.relative_to(repo))] = _sha(path)
    (receipt / "MODULE_CHECKS.json").write_text(json.dumps({"files": files}), encoding="utf-8")
    (receipt / "source_hashes.txt").write_text("".join(
        f"{digest}  {rel}\n" for rel, digest in files.items()), encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "t"], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "receipt"], check=True)
    return repo, receipt


def test_valid_receipt_passes(tmp_path):
    repo, receipt = _receipt(tmp_path)
    assert verify_receipts(receipt, repo)["passed"] is True


def test_untracked_phantom_path_fails(tmp_path):
    repo, receipt = _receipt(tmp_path)
    phantom = receipt / "phantom.txt"
    phantom.write_text("x", encoding="utf-8")
    data = json.loads((receipt / "MODULE_CHECKS.json").read_text())
    data["files"][str(phantom.relative_to(repo))] = _sha(phantom)
    (receipt / "MODULE_CHECKS.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ReceiptError, match="not tracked"):
        verify_receipts(receipt, repo)


def test_hash_mismatch_fails(tmp_path):
    repo, receipt = _receipt(tmp_path)
    (receipt / "REPORT.md").write_text("changed\n", encoding="utf-8")
    with pytest.raises(ReceiptError, match="hash mismatch"):
        verify_receipts(receipt, repo)


def test_duration_mismatch_fails(tmp_path):
    repo, receipt = _receipt(tmp_path)
    status = json.loads((receipt / "STATUS.json").read_text())
    status["full_tests"]["duration_s"] = 9.99
    (receipt / "STATUS.json").write_text(json.dumps(status), encoding="utf-8")
    rel = str((receipt / "STATUS.json").relative_to(repo))
    data = json.loads((receipt / "MODULE_CHECKS.json").read_text())
    data["files"][rel] = _sha(receipt / "STATUS.json")
    (receipt / "MODULE_CHECKS.json").write_text(json.dumps(data), encoding="utf-8")
    src = receipt / "source_hashes.txt"
    lines = [line for line in src.read_text().splitlines() if not line.endswith("STATUS.json")]
    lines.append(f"{data['files'][rel]}  {rel}")
    src.write_text("\n".join(lines) + "\n", encoding="utf-8")
    data["files"][str(src.relative_to(repo))] = _sha(src)
    (receipt / "MODULE_CHECKS.json").write_text(json.dumps(data), encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", str(receipt / "STATUS.json"),
                    str(receipt / "MODULE_CHECKS.json"), str(src)], check=True)
    with pytest.raises(ReceiptError, match="STATUS.json full_tests"):
        verify_receipts(receipt, repo)


def test_generate_runs_one_command_and_writes_txt(tmp_path):
    from tools.research.verify_receipts import generate_receipt
    repo, receipt = _receipt(tmp_path)
    result = generate_receipt(
        receipt, "python3 -c \"print('4 passed in 0.12s')\"", repo=repo)
    assert result["passed"] is True
    assert (receipt / "pytest_full.txt").is_file()
    assert not list(receipt.glob("*.log"))


def test_historical_snapshot_is_checked_separately_from_head(tmp_path):
    repo, receipt = _receipt(tmp_path)
    old = receipt / "old_snapshot.txt"
    old.write_text("historical evidence\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", str(old)], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "old snapshot"], check=True)
    commit = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    digest = _sha(old)
    subprocess.run(["git", "-C", str(repo), "rm", "-q", str(old)], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "remove old snapshot"], check=True)
    module_path = receipt / "MODULE_CHECKS.json"
    data = json.loads(module_path.read_text())
    data["historical"] = {"commit": commit,
                           "files": {"results/research/issue_test/old_snapshot.txt": digest}}
    module_path.write_text(json.dumps(data), encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", str(module_path)], check=True)

    assert verify_receipts(receipt, repo)["passed"] is True
    assert verify_receipts(receipt, repo, historical=True)["historical_paths"] == 1
    data["historical"]["files"]["results/research/issue_test/old_snapshot.txt"] = "0" * 64
    module_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ReceiptError, match="historical hash mismatch"):
        verify_receipts(receipt, repo, historical=True)


def test_no_host_skipped_mismatch_fails(tmp_path):
    repo, receipt = _receipt(tmp_path)
    log = receipt / "no_host_assets.txt"
    log.write_text("4 passed, 1 skipped in 0.10s\n", encoding="utf-8")
    status_path = receipt / "STATUS.json"
    status = json.loads(status_path.read_text())
    status["no_host_assets"] = {"passed": 4, "skipped": 2, "duration_s": 0.10}
    status_path.write_text(json.dumps(status), encoding="utf-8")
    data = json.loads((receipt / "MODULE_CHECKS.json").read_text())
    for path in (log, status_path):
        rel = str(path.relative_to(repo))
        data["files"][rel] = _sha(path)
    (receipt / "MODULE_CHECKS.json").write_text(json.dumps(data), encoding="utf-8")
    src = receipt / "source_hashes.txt"
    lines = [line for line in src.read_text().splitlines()
             if not line.endswith(("no_host_assets.txt", "STATUS.json"))]
    for path in (log, status_path):
        lines.append(f"{_sha(path)}  {path.relative_to(repo)}")
    src.write_text("\n".join(lines) + "\n", encoding="utf-8")
    data["files"][str(src.relative_to(repo))] = _sha(src)
    (receipt / "MODULE_CHECKS.json").write_text(json.dumps(data), encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", str(log), str(status_path),
                    str(src), str(receipt / "MODULE_CHECKS.json")], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "no-host count"], check=True)
    with pytest.raises(ReceiptError, match="no_host_assets.skipped"):
        verify_receipts(receipt, repo)
