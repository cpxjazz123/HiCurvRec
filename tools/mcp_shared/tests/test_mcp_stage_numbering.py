from __future__ import annotations

import json
import subprocess
from pathlib import Path

from tools.mcp_shared import transport

ROOT = Path(__file__).resolve().parents[3]

EXPECTED_TOOLS = {
    "stage2": {
        "stage2_generate_target",
        "stage2_verify_target",
        "stage2_compare_targets",
        "stage2_canonical_views",
        "stage2_target_status",
    },
    "stage3": {
        "stage3_start",
        "stage3_status",
        "stage3_stop",
        "stage3_determinism_phase_a",
    },
    "stage4": {"stage4_start", "stage4_status"},
    "stage5": {
        "stage5_collect",
        "stage5_validation_paired",
        "stage5_sid_layers",
        "stage5_target_geometry",
    },
}


def _tools_list(server: Path) -> tuple[dict, dict]:
    messages = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "1"},
            },
        },
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    ]
    completed = subprocess.run(
        ["/usr/bin/python3", str(server)],
        input="\n".join(json.dumps(item) for item in messages) + "\n",
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    replies = [
        json.loads(line) for line in completed.stdout.splitlines() if line.strip()
    ]
    return replies[0]["result"]["serverInfo"], replies[1]["result"]


def test_mcp_config_maps_pipeline_stages_to_role_servers() -> None:
    config = json.loads((ROOT / ".omp/mcp.json").read_text(encoding="utf-8"))
    servers = config["mcpServers"]
    assert set(servers) == set(EXPECTED_TOOLS)
    for stage, expected in EXPECTED_TOOLS.items():
        entry = servers[stage]
        assert entry["type"] == "stdio"
        assert entry["args"][0].endswith(f"tools/{stage}/server.py")
        if stage == "stage2":
            assert int(entry["timeout"]) >= 900000


def test_each_server_lists_tools_for_its_new_stage_number() -> None:
    for stage, expected in EXPECTED_TOOLS.items():
        info, result = _tools_list(ROOT / f"tools/{stage}/server.py")
        assert info["name"] == f"genrec-{stage}"
        actual = {tool["name"] for tool in result["tools"]}
        assert actual == expected, f"{stage}: {actual}"


def test_transport_injects_deterministic_metadata_for_lifecycle_tools(monkeypatch) -> None:
    for name in (
        "stage3_start",
        "stage3_status",
        "stage3_stop",
        "stage4_start",
        "stage4_status",
    ):
        monkeypatch.setattr(
            transport,
            "TOOLS",
            {name: {"fn": lambda: {"ok": True}, "args": {}}},
        )
        text, is_error = transport.dispatch_tool(name, {})
        assert is_error is False
        payload = json.loads(text)
        assert payload["ok"] is True
        assert payload["bootstrap_version"] == "issue987.v1"
        assert "bootstrap_env_sha256" in payload
