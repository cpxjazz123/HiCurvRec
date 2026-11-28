"""The floor installer must protect the r48k2-era quantiser (issue #290, owner option A).

The historical r48k2 (2026-11-11) predates the floor (2026-11-19) and its ``model/layers.py``
has no ``from distances import build_distance`` import, so the `euclid` family's anchors did not
match and every formal launch of issue #290 died with ``UnknownTree`` before the first epoch.
This is the reproduction: the candidate tree is copied, the floor is installed through the
content-based family inference, and the patched quantiser is required to pass the probe on the
collapsed cost matrix in a fresh interpreter.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from tools.research.stage2.anticollapse import patch_tree  # noqa: E402

CANDIDATE = ROOT / "stage2_RQ-VAE" / "TIGER_r48c10_rq"


def test_floor_installs_into_the_legacy_r48k2_quantiser():
    assert CANDIDATE.is_dir(), "the issue-290 candidate tree must exist"
    workspace = Path(tempfile.mkdtemp(prefix="floor_legacy_", dir=ROOT / "results" / "research"))
    tree = workspace / "TIGER_legacy_probe"
    try:
        shutil.copytree(CANDIDATE, tree, ignore=shutil.ignore_patterns("__pycache__", "logs"))
        assert patch_tree.infer_family(tree) == "euclid_legacy"
        result = patch_tree.apply_floor(tree)
        assert result["changed"] is True, result
        assert (tree / patch_tree.TARGET_NAME).is_file()
        text = (tree / "model" / "layers.py").read_text(encoding="utf-8")
        for marker in ("constrained_assignment(", "verify_assignment(", "verify_codebook(",
                       "ASSIGNMENT_FLOOR = 1"):
            assert marker in text, marker
        assert patch_tree.unguarded_sites(tree) == []
        again = patch_tree.apply_floor(tree)
        assert again["changed"] is False, again
        assert (tree / "model" / "layers.py").read_text(encoding="utf-8").count(
            "verify_assignment(") == text.count("verify_assignment(")
        verification = patch_tree.verify_tree(tree, python=sys.executable)
        assert verification["ok"] is True, verification
    finally:
        shutil.rmtree(workspace, ignore_errors=True)


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
