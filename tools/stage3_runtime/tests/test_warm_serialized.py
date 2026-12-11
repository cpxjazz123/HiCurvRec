"""Regression: two sequential daemon requests must both answer (no fork-from-thread wedge)."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SOCK = "/dev/shm/genrec-stage3-warm-test.sock"


def _request(payload: dict, timeout: float = 20.0) -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        sock.connect(SOCK)
        sock.sendall(json.dumps(payload).encode() + b"\n")
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = sock.recv(65536)
            assert chunk, "daemon closed without a reply"
            buf += chunk
    return json.loads(buf.decode())


def test_two_requests_answered():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO)
    if os.path.exists(SOCK):
        os.unlink(SOCK)
    daemon = subprocess.Popen(
        [ "/home/wlia0047/ar57_scratch/wenyu/genrec_env/bin/python3.10", "-c",
         "import sys; sys.argv=['d']; import tools.stage3_runtime.warm_daemon as w; w.SOCK_TEMPLATE=%r; w.serve()" % SOCK],
        cwd=str(REPO), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        ready = False
        for _ in range(600):
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
                    probe.settimeout(0.5)
                    probe.connect(SOCK)
                ready = True
                break
            except OSError:
                time.sleep(0.2)
        assert ready, "daemon socket not connectable"
        script = "/bin/true"
        for _ in range(2):
            reply = _request({"script": script, "env": {}, "log": "/dev/null", "banner": ""})
            assert "rc" in reply
    finally:
        daemon.terminate()
        daemon.wait(timeout=10)
        if os.path.exists(SOCK):
            os.unlink(SOCK)
