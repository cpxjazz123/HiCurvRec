"""Issue #452: the shared MCP server must parse and keep one fail-closed gate."""
from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SERVER = REPO / "tools/genrec-mcp/server.py"


def load_shared():
    sys.path.insert(0, str(REPO / "tools/stage3"))
    spec = importlib.util.spec_from_file_location("stage3_server_test", REPO / "tools/stage3/server.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.load_shared()


class _Done:
    def __init__(self, stdout="", stderr="", returncode=0):
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode


def test_whole_server_parses_and_has_one_gate():
    tree = ast.parse(SERVER.read_text(encoding="utf-8"))
    names = [node.name for node in tree.body
             if isinstance(node, ast.FunctionDef) and node.name == "stage3_sid_quality"]
    assert names == ["stage3_sid_quality"]


def test_gate_accepts_valid_json(monkeypatch):
    shared = load_shared()
    monkeypatch.setattr(shared.subprocess, "run",
                        lambda *a, **k: _Done('{"allow": true, "collision": 0.1}\n'))
    verdict = shared.stage3_sid_quality(Path("/nonexistent/item_sids.json"))
    assert verdict == {"allow": True, "collision": 0.1}


def test_gate_refuses_empty_output(monkeypatch):
    shared = load_shared()
    monkeypatch.setattr(shared.subprocess, "run", lambda *a, **k: _Done("", "boom", 1))
    verdict = shared.stage3_sid_quality(Path("/nonexistent/item_sids.json"))
    assert verdict["allow"] is False
    assert "SID quality measurement failed" in verdict["reason"]


def test_gate_refuses_invalid_json(monkeypatch):
    shared = load_shared()
    monkeypatch.setattr(shared.subprocess, "run", lambda *a, **k: _Done("not-json\n", "", 0))
    verdict = shared.stage3_sid_quality(Path("/nonexistent/item_sids.json"))
    assert verdict["allow"] is False
    assert "SID quality measurement failed" in verdict["reason"]
