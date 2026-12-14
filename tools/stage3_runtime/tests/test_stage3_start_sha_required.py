"""Issue #1193: Stage3 formal start must never bypass the SHA lock."""
import pytest
from tools.stage3_runtime import service


@pytest.mark.parametrize("value", [None, "", "   "])
def test_stage3_start_requires_expected_sha(value):
    result = service.tool_stage3_start(None, expected_sha=value)
    assert result["started"] is False
    assert "expected_sha is required" in result["refused"]
