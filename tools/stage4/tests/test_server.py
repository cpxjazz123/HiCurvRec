"""The Stage4 server mounts exactly the audit tool from the shared registry."""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.stage4 import server as S  # noqa: E402


def test_stage4_tool_is_registered():
    shared = S.load_shared()
    assert S.TOOL_NAMES == ("stage4_audit",)
    assert "stage4_audit" in shared.ALL_TOOLS
    schema = shared.tool_schema("stage4_audit")
    assert schema["name"] == "stage4_audit"
    assert set(schema["inputSchema"]["properties"]) == {
        "arm", "generation", "include_passing"}
    assert schema["inputSchema"]["required"] == []
