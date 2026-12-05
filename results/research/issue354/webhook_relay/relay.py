"""GitHub-webhook relay -> local pi-routines API (issue #354 watch).

GitHub posts an ``issues`` event to ``POST /hook/<path_secret>``. The relay:
  1. verifies ``X-Hub-Signature-256`` against the configured GitHub secret,
  2. forwards every issue action except ``closed`` (owner 2026-12-05: reopened,
     edited, labeled, assigned, ... all trigger every configured routine),
  3. forwards ``{"text": "..."}`` to the routine's local trigger endpoint with
     ``Host`` rewritten to the loopback authority the pi-routines server
     requires, and the per-routine bearer token read fresh from tokens.json.

Only the fixed target URL is reachable; the path secret and HMAC are both
required. Bind to 127.0.0.1 and expose through a tunnel (cloudflared).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import sys
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
TOKENS = Path(CONFIG["tokens_file"]).expanduser()
MAX_BODY = 256 * 1024
SKIP_ACTIONS = {"closed"}


def token_for(routine_id: str) -> str | None:
    try:
        data = json.loads(TOKENS.read_text(encoding="utf-8"))
    except Exception:
        return None
    return (data.get("tokens") or {}).get(routine_id)


def verify(sig_header: str | None, body: bytes) -> bool:
    if not sig_header or not sig_header.startswith("sha256="):
        return False
    digest = hmac.new(CONFIG["github_secret"].encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest("sha256=" + digest, sig_header)


def _routines() -> list[dict]:
    if "routines" in CONFIG:
        return list(CONFIG["routines"])
    return [{"id": CONFIG["routine_id"], "api_url": CONFIG["api_url"]}]


def forward_one(text: str, routine: dict) -> tuple[int, str]:
    routine_id = routine["id"]
    token = token_for(routine_id)
    if not token:
        return 503, f"{routine_id}: routine token missing (run /routine-token generate)"
    payload = json.dumps({"text": text}).encode()
    req = urllib.request.Request(
        routine.get("api_url", CONFIG["api_url"]),
        data=payload,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + token,
            "Host": CONFIG["api_host"],
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, f"{routine_id}: " + resp.read(200).decode(errors="replace")
    except urllib.error.HTTPError as err:
        return err.code, f"{routine_id}: " + err.read(200).decode(errors="replace")
    except Exception as err:
        return 502, f"{routine_id}: routine api unreachable: {type(err).__name__}"


def forward(text: str) -> tuple[int, str]:
    results = [forward_one(text, routine) for routine in _routines()]
    ok = all(200 <= code < 300 for code, _ in results)
    return (202 if ok else 502), "; ".join(body for _, body in results)


class Handler(BaseHTTPRequestHandler):
    server_version = "relay/1.0"

    def _send(self, code: int, body: str) -> None:
        data = body.encode()
        self.send_response(code)
        self.send_header("content-type", "text/plain; charset=utf-8")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # health probe
        if self.path == "/healthz":
            self._send(200, "ok\n")
        else:
            self._send(404, "not found\n")

    def do_POST(self) -> None:
        expected = "/hook/" + CONFIG["path_secret"]
        if self.path != expected:
            self._send(404, "not found\n")
            return
        length = int(self.headers.get("content-length") or 0)
        if length <= 0 or length > MAX_BODY:
            self._send(413, "bad length\n")
            return
        body = self.rfile.read(length)
        if not verify(self.headers.get("x-hub-signature-256"), body):
            self._send(401, "bad signature\n")
            return
        if self.headers.get("x-github-event") != "issues":
            self._send(204, "")
            return
        try:
            event = json.loads(body)
        except Exception:
            self._send(400, "bad json\n")
            return
        action = event.get("action")
        if action in SKIP_ACTIONS:
            self._send(204, "")
            return
        issue = event.get("issue") or {}
        text = (
            f"GitHub issues 事件: action={action} repo={event.get('repository', {}).get('full_name')} "
            f"issue=#{issue.get('number')} title={issue.get('title')!r} labels="
            f"{[l.get('name') for l in issue.get('labels', [])]} url={issue.get('html_url')} "
            f"at={time.strftime('%Y-%m-%dT%H:%M:%S')}"
        )
        code, detail = forward(text)
        sys.stderr.write(f"[relay] {action} #{issue.get('number')} -> {code}\n")
        self._send(code, detail + "\n")


def main() -> int:
    server = ThreadingHTTPServer((CONFIG["bind_host"], CONFIG["bind_port"]), Handler)
    sys.stderr.write(f"[relay] listening on {CONFIG['bind_host']}:{CONFIG['bind_port']}\n")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
