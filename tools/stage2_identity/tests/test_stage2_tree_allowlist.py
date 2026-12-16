"""Stage2 tree resolution allows frozen baseline trees for stage2_start."""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
import tools.stage2_identity as identity  # noqa: E402


def _tree(root: Path, rel: str) -> Path:
    tree = root / rel
    tree.mkdir(parents=True)
    (tree / "train_rqvae.py").write_text("# placeholder\n")
    return tree


def test_stage2_trees_and_resolution_include_baseline(monkeypatch, tmp_path):
    root = tmp_path / "stage2_RQ-VAE"
    active = _tree(root, "TIGER_2018_active_rq")
    reproduced = _tree(root, "reproduce/TIGER_2018_cost3_rq")
    baseline = _tree(root, "baseline/TIGER_2018_base_rq")
    archived = _tree(root, "_archive/TIGER_2018_old_rq")
    monkeypatch.setattr(identity, "STAGE2_ROOT", root)

    trees = identity.stage2_trees()
    assert baseline in trees
    assert active in trees and reproduced in trees
    assert archived not in trees

    resolved, problem = identity.resolve_stage2_tree(str(baseline))
    assert problem is None and resolved == baseline
    by_name, problem = identity.resolve_stage2_tree("TIGER_2018_base_rq")
    assert problem is None and by_name == baseline
