from tools.stage3_runtime import service


def test_stage3_start_requires_expected_sha():
    out = service.tool_stage3_start("missing.json")
    assert out["started"] is False
    assert "expected_sha is required" in out["refused"]
