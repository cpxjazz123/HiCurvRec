"""Minimal stdio JSON-RPC driver for the repository's own MCP servers.

The harness in this session has no MCP mount, but the server implementations are the
only sanctioned entry points. This driver speaks their protocol directly: initialize,
then one tools/call. It does not import or reimplement any server logic.
"""
from __future__ import annotations

import json
import subprocess
import sys

REPO = "/fs04/ar57/wenyu/GeneRec"
SERVERS = {
    "stage2": REPO + "/tools/stage2/server.py",
    "stage3": REPO + "/tools/stage3/server.py",
}


def main() -> None:
    server = sys.argv[1]
    tool = sys.argv[2]
    arguments = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    process = subprocess.Popen(
        ["/usr/bin/python3", SERVERS[server]],
        cwd=REPO, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, bufsize=1,
    )

    def send(message):
        process.stdin.write(json.dumps(message) + "\n")
        process.stdin.flush()

    def read_response(wanted_id):
        while True:
            line = process.stdout.readline()
            if not line:
                raise SystemExit("server closed: " + process.stderr.read())
            payload = json.loads(line)
            if payload.get("id") == wanted_id:
                return payload

    send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
          "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                     "clientInfo": {"name": "issue369-driver", "version": "1"}}})
    read_response(1)
    send({"jsonrpc": "2.0", "method": "notifications/initialized"})
    send({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
          "params": {"name": tool, "arguments": arguments}})
    response = read_response(2)
    for block in response.get("result", {}).get("content", []):
        if block.get("type") == "text":
            print(block["text"])
    process.stdin.close()
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()


if __name__ == "__main__":
    main()
