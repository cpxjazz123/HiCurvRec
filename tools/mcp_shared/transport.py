"""Generic MCP stdio transport shared by the three genrec servers."""
from __future__ import annotations

import json
import sys

from tools.mcp_shared.core import REPO, PROTOCOL_VERSION, SERVER_VERSION

TOOLS: dict[str, dict] = {}
SERVER_NAME = "genrec-mcp"


def tool_schema(name: str) -> dict:
    spec = TOOLS[name]
    properties = {}
    required = []
    for arg, kind in spec["args"].items():
        if kind.startswith("boolean"):
            properties[arg] = {"type": "boolean", "default": False}
        elif kind.startswith("integer"):
            properties[arg] = {"type": "integer"}
        elif kind.startswith("object"):
            properties[arg] = {
                "type": "object",
                "description": "the mechanism declaration as the seven contract groups",
            }
        else:
            properties[arg] = {"type": "string"}
        if "optional" not in kind:
            required.append(arg)
    return {
        "name": name,
        "description": spec["description"],
        "inputSchema": {"type": "object", "properties": properties, "required": required},
    }


def deterministic_metadata() -> dict:
    """Issue #987: the bootstrap identity every start/status payload carries."""
    import hashlib as _hashlib
    import os
    keys = ("GENREC_DETERMINISTIC", "DETERMINISM_SEED", "CUBLAS_WORKSPACE_CONFIG",
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "PYTHONHASHSEED")
    snapshot = json.dumps({key: os.environ.get(key) for key in keys}, sort_keys=True)
    return {"deterministic": os.environ.get("GENREC_DETERMINISTIC") == "1",
            "nondeterministic_opt_out": os.environ.get("GENREC_ALLOW_NONDETERMINISTIC") == "1",
            "bootstrap_version": "issue987.v1",
            "bootstrap_env_sha256": _hashlib.sha256(snapshot.encode()).hexdigest()}


def dispatch_tool(name: str, arguments: dict) -> tuple[str, bool]:
    if name not in TOOLS:
        return json.dumps({"error": f"unknown tool {name}"}), True
    spec = TOOLS[name]
    kwargs = {}
    for arg in spec["args"]:
        if arg in arguments:
            kwargs[arg] = arguments[arg]
        elif spec["args"][arg].startswith("boolean"):
            kwargs[arg] = False
        elif spec["args"][arg].startswith("integer"):
            kwargs[arg] = 40
        else:
            kwargs[arg] = None
    try:
        result = spec["fn"](**kwargs)
        if isinstance(result, dict) and name in (
                "stage2_start", "stage2_status", "stage2_stop",
                "stage3_start", "stage3_status"):
            for key, value in deterministic_metadata().items():
                result.setdefault(key, value)
        return json.dumps(result, indent=2, default=str), False
    except Exception as exc:
        return json.dumps({"error": f"{type(exc).__name__}: {exc}"}), True


def respond(message_id, result=None, error=None) -> None:
    payload = {"jsonrpc": "2.0", "id": message_id}
    if error is not None:
        payload["error"] = error
    else:
        payload["result"] = result
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def handle(message: dict) -> None:
    method = message.get("method")
    message_id = message.get("id")
    if method == "initialize":
        respond(message_id, {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
        })
    elif method == "notifications/initialized":
        return
    elif method == "ping":
        respond(message_id, {})
    elif method == "tools/list":
        respond(message_id, {"tools": [tool_schema(name) for name in TOOLS]})
    elif method == "tools/call":
        params = message.get("params") or {}
        text, is_error = dispatch_tool(params.get("name", ""), params.get("arguments") or {})
        respond(message_id, {"content": [{"type": "text", "text": text}], "isError": is_error})
    elif method in ("resources/list", "prompts/list"):
        key = "resources" if method.startswith("resources") else "prompts"
        respond(message_id, {key: []})
    elif message_id is not None:
        respond(message_id, error={"code": -32601, "message": f"method not found: {method}"})


def serve(tools: dict, server_name: str) -> None:
    global TOOLS, SERVER_NAME
    TOOLS = tools
    SERVER_NAME = server_name
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError as exc:
            print(f"[genrec-mcp] bad json: {exc}", file=sys.stderr, flush=True)
            continue
        try:
            handle(message)
        except Exception as exc:
            print(f"[genrec-mcp] handler error: {exc}", file=sys.stderr, flush=True)
            if message.get("id") is not None:
                respond(message["id"], error={"code": -32603, "message": str(exc)})
