from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
def test_hooks_exist_and_check_path():
    for name in ("pre-commit", "pre-push"):
        text = (REPO / ".githooks" / name).read_text()
        assert "core.hooksPath" in text and "verify_receipts" in text
