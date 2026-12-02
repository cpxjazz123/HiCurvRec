"""Issue #457: historical metrics are checked before they can be overwritten."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[4]
sys_path = str(REPO)
import sys
sys.path.insert(0, sys_path)
sys.path.insert(0, str(REPO / "tools" / "stage4"))

from tools.stage4.target_identity import TargetIdentityError  # noqa: E402

OLD = {
    "path": "results/research/issue378/graph_coords.npz",
    "sha256": "a386926afbe315bf0e41703652218f11011409134f87e124dd69b4e5db9971ef",
    "content_digest": "3b77e7b0f69713ef3e20e1c765e85bd29029f043b8b3ed70aa447e03afae219c",
    "rule_id": "issue378",
}
NEW = {
    "path": "results/research/curvature_gain/graph_coords_possupp.npz",
    "sha256": "d9e036549476da59db4d1a300f7d56c4c97f5b8cbe458da65f6abe2407e75f93",
    "content_digest": "230f6048b6e68d61c64ed72ab247f397ef2a5d5debe2816f5a54b82f617004b7",
    "rule_id": "curvature_gain.positive_suppression.v1",
}


def load(name: str):
    path = REPO / "results/research/curvature_gain" / name
    spec = importlib.util.spec_from_file_location("production_" + name[:-3], path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", ["stage2_metrics_pos.py", "stage2_metrics_prune.py"])
def test_old_record_is_rejected_without_rewrite(tmp_path, name):
    module = load(name)
    record = tmp_path / "record.json"
    record.write_text(json.dumps({"graph_target": OLD}))
    before = record.read_bytes()
    target = SimpleNamespace(identity=lambda: NEW)
    with pytest.raises(TargetIdentityError):
        module.check_existing_record(record, target)
    assert record.read_bytes() == before


@pytest.mark.parametrize("name", ["stage2_metrics_pos.py", "stage2_metrics_prune.py"])
def test_production_source_no_longer_self_validates(name):
    source = (REPO / "results/research/curvature_gain" / name).read_text()
    assert "validate_metrics_binding(report, target)" not in source
    assert "check_existing_record(output, target)" in source
