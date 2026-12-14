import json
import subprocess
from pathlib import Path

from tools.research import generate_receipt as G


def _repo(tmp_path):
    repo = tmp_path / "repo"
    (repo / "results/research/issue_test").mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "t"], check=True)
    return repo


def test_parse_passes_and_duration(tmp_path):
    p = tmp_path / "receipt_gate_test.txt"
    p.write_text("3 passed, 1 warning in 0.42s\n", encoding="utf-8")
    assert G.parse(p) == {"passed": 3, "failed": 0, "duration_s": 0.42}


def test_generate_runs_one_command_and_writes_canonical_receipt(tmp_path):
    repo = _repo(tmp_path)
    receipt = repo / "results/research/issue_test"
    result = G.generate(
        receipt,
        f"{__import__('sys').executable} -c \"print('4 passed in 0.12s')\"",
        repo=repo,
    )
    assert result["passed"] is True
    assert (receipt / "pytest_full.txt").is_file()
    assert not list(receipt.glob("*.log"))
    status = json.loads((receipt / "STATUS.json").read_text())
    assert status["full_tests"] == {"passed": 4, "failed": 0, "duration_s": 0.12}
    for name in ("REPORT.md", "RUN_LOG.md"):
        text = (receipt / name).read_text()
        assert "4 passed in 0.12s" in text and "exit code: 0" in text
    # The generator has already staged the receipt, so verify_receipts accepts
    # every manifest path as tracked.
    assert result["paths"] >= 4


def test_generate_rejects_missing_pytest_summary(tmp_path):
    repo = _repo(tmp_path)
    receipt = repo / "results/research/issue_test"
    try:
        G.generate(receipt, f"{__import__('sys').executable} -c \"print('not a pytest run')\"",
                    repo=repo)
    except G.ReceiptGenerationError:
        pass
    else:
        raise AssertionError("missing pytest summary was accepted")
    assert (receipt / "pytest_full.txt").is_file()
    assert not list(receipt.glob("*.log"))
