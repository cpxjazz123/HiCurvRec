"""Regression tests for the Stage2 MCP refactor (Issue #1055).

The refactor moved the Stage2 runtime out of ``tools/research`` but left the
worker calling a removed ``machine_admission`` and the determinism probe
pointing at the deleted ``tools/research/determinism/run_det.py``.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def _service():
    before = dict(os.environ)
    spec = importlib.util.spec_from_file_location(
        "mcp_server_issue1055", REPO / "tools" / "stage2_runtime" / "service.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["mcp_server_issue1055"] = module
    spec.loader.exec_module(module)
    os.environ.clear()
    os.environ.update(before)
    return module


def test_machine_admission_exists_and_has_worker_shape(tmp_path, monkeypatch):
    service = _service()
    report = {
        "passed": True,
        "checks": [{"status": "PASS", "name": "entry", "detail": "ok"}],
        "digest": "d" * 64,
        "checks_fingerprint": "f" * 12,
        "graph_identity": "g" * 16,
    }
    monkeypatch.setattr(service, "_conformance_report", lambda tree, digest: report)
    tree = tmp_path / "candidate"
    tree.mkdir()
    (tree / "train_rqvae.py").write_text("# dummy trainer\n", encoding="utf-8")
    admitted = service.machine_admission(tree)
    assert admitted["passed"] is True
    assert admitted["source_digest"] == report["digest"]
    assert admitted["checks_fingerprint"] == report["checks_fingerprint"]
    assert admitted["graph_identity"] == report["graph_identity"]
    assert admitted["checks"] == report["checks"]


def test_determinism_probe_uses_the_shared_runtime_path(tmp_path, monkeypatch):
    service = _service()
    seen = []

    def fake_run(cmd, **kwargs):
        seen.append(cmd)
        out = Path(cmd[cmd.index("--out") + 1])
        out.mkdir(parents=True, exist_ok=True)
        (out / "run.json").write_text(json.dumps({
            "first_batch_sha": "a",
            "init_sha": "b",
            "epoch_loss_sha": "c",
            "sid_sha": "d",
        }), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(service.subprocess, "run", fake_run)
    gate = service.run_stage2_determinism_probe(
        tmp_path / "tree", tmp_path / "out", 42, 10)
    assert gate["status"] == "passed"
    assert len(seen) == 2
    assert seen[0][1].endswith("tools/mcp_shared/determinism/run_det.py")
    assert "tools/research/determinism" not in " ".join(seen[0])


def test_stage2_service_has_no_deleted_research_paths():
    service = _service()
    source = Path(service.__file__).read_text(encoding="utf-8")
    assert "def machine_admission" in source
    assert "tools/mcp_shared/determinism/run_det.py" in source
    assert "tools/research/determinism" not in source


def test_core_determinism_bootstrap_points_at_the_live_sitecustomize():
    core = (REPO / "tools" / "mcp_shared" / "core.py").read_text(encoding="utf-8")
    assert 'REPO / "tools" / "mcp_shared" / "determinism"' in core
    assert "tools/research/determinism" not in core
    assert (REPO / "tools" / "mcp_shared" / "determinism" / "sitecustomize.py").is_file()
