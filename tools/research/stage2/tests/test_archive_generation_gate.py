"""A new Stage3 run must consume an immutable `_runs` generation.

A direct `launcher.launch(...)` on a live candidate tree writes its checkpoint into
`results/stage2_RQ-VAE/<arm>/`, not into an `_runs/<run_id>/<arm>/result` workspace.
Such a checkpoint has no executed-run provenance, so the R2 archiver correctly
refuses it *after* the whole Stage3 run has been paid for.  This test pins the
earlier gate: an unarchived top-level SID is refused before dispatch.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.issue252 import run_workspace  # noqa: E402
from tools.issue252.archive_audit import sha256  # noqa: E402
from tools.research.stage2 import launcher  # noqa: E402


def _top_level_sid(root: Path) -> Path:
    folder = root / "results" / "stage2_RQ-VAE" / "TIGER_test_rq"
    folder.mkdir(parents=True)
    sid = folder / "item_sids.json"
    sid.write_text('{"1": [0, 1, 2]}', encoding="utf-8")
    return sid


def test_an_unarchived_top_level_sid_is_refused(tmp_path):
    sid = _top_level_sid(tmp_path)
    with pytest.raises(ValueError) as refused:
        run_workspace.require_formal_sid(tmp_path, sid, archived=set())
    assert "immutable" in str(refused.value)
    assert "rebind_top_level_run" in str(refused.value)


def test_an_already_archived_legacy_sid_keeps_its_historical_route(tmp_path):
    sid = _top_level_sid(tmp_path)
    assert run_workspace.require_formal_sid(
        tmp_path, sid, archived={sha256(sid)}) is None


def test_an_immutable_generation_is_returned(tmp_path):
    tree = tmp_path / "stage2_RQ-VAE" / "TIGER_test_rq"
    tree.mkdir(parents=True)
    (tree / "train_rqvae.py").write_text("ARM_NAME = 'TIGER_test_rq'\n", encoding="utf-8")
    (tree / "model").mkdir()
    (tree / "model" / "__init__.py").write_text("", encoding="utf-8")
    run = run_workspace.freeze_run(tmp_path, tree, "stage2_test", "TIGER_test_rq")
    sid = Path(run["result"]) / "item_sids.json"
    sid.write_text('{"1": [0, 1, 2]}', encoding="utf-8")
    found = run_workspace.require_formal_sid(tmp_path, sid, archived=set())
    assert found is not None
    assert found["run_id"] == "stage2_test"


def test_a_direct_launch_leaves_a_recovery_marker(tmp_path):
    tree = tmp_path / "stage2_RQ-VAE" / "TIGER_marker_rq"
    tree.mkdir(parents=True)
    entry = tree / "train_rqvae.py"
    entry.write_text("", encoding="utf-8")
    result = tmp_path / "result"
    result.mkdir()
    (result / "rqvae_best.pth").write_bytes(b"weights")
    launcher._record_unprovenanced(entry, result)
    marker = result / "PROVENANCE_MISSING.json"
    assert marker.is_file()
    text = marker.read_text(encoding="utf-8")
    assert "rebind_top_level_run" in text
    assert "TIGER_marker_rq" in text
