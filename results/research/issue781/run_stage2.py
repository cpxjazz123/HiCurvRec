#!/usr/bin/env python3
"""Run the frozen RQ-OPQ Stage2 through the official stage2_start path inside the
4xL40S Slurm allocation (the login node sees one A100, so the MCP server itself
cannot reach the four cards).  This is a thin driver: all admission, smoke,
workspace freezing and launching still happen in tools/genrec-mcp/server.py.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path("/fs04/ar57/wenyu/GeneRec")
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("genrec_server", ROOT / "tools/genrec-mcp/server.py")
server = importlib.util.module_from_spec(spec)
assert spec.loader is not None
sys.modules["genrec_server"] = server
spec.loader.exec_module(server)

SOURCE_DIR = "reproduce/TIGER_2018_rqopq_rq"
STATE_KEY = "stage2__TIGER_2018_rqopq_rq"
STARTED = time.time()
start = server.tool_stage2_start(SOURCE_DIR)
print("START " + json.dumps(start, sort_keys=True), flush=True)
if start.get("refused"):
    print("REFUSED " + str(start["refused"]), flush=True)
    raise SystemExit(2)

last = None
status = "unknown"
deadline = time.time() + 2 * 3600 + 600
while time.time() < deadline:
    state = server.load_state(STATE_KEY)
    status = state.get("status") or "unknown"
    snapshot = {
        key: state.get(key)
        for key in ("status", "run_id", "pid", "worker_pid", "exit_code",
                    "refused", "completion_receipt", "result_dir",
                    "source_digest", "launched_at")
    }
    if snapshot != last:
        print("STATE " + json.dumps(snapshot, sort_keys=True), flush=True)
        last = snapshot
    metrics = Path(state.get("metrics") or state.get("result_dir", "") / "logs" / "training_metrics.jsonl")
    if metrics.is_file():
        lines = metrics.read_text(encoding="utf-8", errors="replace").splitlines()
        if lines:
            print("METRICS " + lines[-1][:500], flush=True)
    if status in {"completed", "failed", "refused"}:
        break
    time.sleep(30)
else:
    print("TIMEOUT", flush=True)
    raise SystemExit(3)

print("FINAL " + json.dumps({
    "status": status,
    "elapsed_s": round(time.time() - STARTED, 1),
    "run_id": state.get("run_id"),
    "exit_code": state.get("exit_code"),
    "completion_receipt": state.get("completion_receipt"),
    "result_dir": state.get("result_dir"),
    "refused": state.get("refused"),
}, sort_keys=True), flush=True)
raise SystemExit(0 if status == "completed" else 1)
