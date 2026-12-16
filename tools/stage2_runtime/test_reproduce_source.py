"""Issue #504: the formal Stage2 source may live under stage2_RQ-VAE/reproduce."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from tools.stage2_runtime.run_workspace import freeze_run  # noqa: E402


def _tree(root: Path, rel: str) -> Path:
    tree = root / "stage2_RQ-VAE" / rel
    tree.mkdir(parents=True)
    (tree / "train_rqvae.py").write_text("# placeholder\n")
    return tree


def test_reproduce_tree_passes_the_source_guard(tmp_path):
    tree = _tree(tmp_path, "reproduce/TIGER_2018_cost3_rq")
    try:
        freeze_run(tmp_path, tree, "run", "TIGER_2018_cost3_rq")
    except ValueError as exc:
        assert "must be a Stage2 candidate tree" not in str(exc), str(exc)


def test_baseline_tree_passes_the_source_guard(tmp_path):
    tree = _tree(tmp_path, "baseline/TIGER_2018_base_rq")
    try:
        freeze_run(tmp_path, tree, "run", "TIGER_2018_base_rq")
    except ValueError as exc:
        assert "must be a Stage2 candidate tree" not in str(exc), str(exc)


def test_deep_nested_tree_is_refused(tmp_path):
    tree = _tree(tmp_path, "some/other/ARM")
    with pytest.raises(ValueError, match="must be a Stage2 candidate tree"):
        freeze_run(tmp_path, tree, "run", "ARM")
