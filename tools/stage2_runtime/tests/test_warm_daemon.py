"""Regression: the Stage 2 warm daemon serves a single-card request end to end."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from tools.stage2_runtime import contract  # noqa: E402
SOCK = "/dev/shm/genrec-stage2-warm.sock"
RUNTIME = REPO / "results/research/_mcp_runtime"


def _alive() -> bool:
    if not os.path.exists(SOCK):
        return False
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
            probe.settimeout(1.0)
            probe.connect(SOCK)
        return True
    except OSError:
        return False


def test_daemon_serves_a_request():
    if not _alive():
        if os.path.exists(SOCK):
            os.unlink(SOCK)
        RUNTIME.mkdir(parents=True, exist_ok=True)
        with open(RUNTIME / "warm_daemon_test.log", "ab") as handle:
            subprocess.Popen(
                [contract.STAGE2_PYTHON, str(REPO / "tools/stage2_runtime/warm_daemon.py")],
                stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.time() + 240
        while time.time() < deadline and not _alive():
            time.sleep(2.0)
    assert _alive(), "stage2 warm daemon did not come up"
    probe = RUNTIME / "warm_stage2_probe.py"
    probe.write_text(
        "import os, sys\n"
        "print('[probe]', os.getcwd(), os.environ.get('GENREC_SINGLE_GPU'))\n"
        "sys.exit(0)\n", encoding="utf-8")
    log = RUNTIME / "warm_stage2_test_probe.log"
    request = {"script": str(probe), "cwd": str(REPO),
               "env": {"GENREC_SINGLE_GPU": "1"}, "log": str(log), "banner": "[warm fork] test"}
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(120)
        sock.connect(SOCK)
        sock.sendall(json.dumps(request).encode() + b"\n")
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = sock.recv(65536)
            if not chunk:
                break
            buf += chunk
    assert json.loads(buf.decode()) == {"rc": 0}
    text = log.read_text(encoding="utf-8", errors="ignore")
    assert "[warm fork] test" in text and str(REPO) in text


def test_launcher_spawns_daemon_with_stage2_interpreter():
    from tools.stage2_runtime import launcher

    command = launcher._warm_daemon_command(REPO / "tools/stage2_runtime/warm_daemon.py")
    assert command[0] == contract.STAGE2_PYTHON


def test_launcher_resolves_the_live_stage2_warm_daemon():
    source = (REPO / "tools" / "stage2_runtime" / "launcher.py").read_text()
    assert '"tools" / "stage2_runtime" / "warm_daemon.py"' in source
    assert '"tools" / "research" / "stage2"' not in source
    assert (REPO / "tools" / "stage2_runtime" / "warm_daemon.py").is_file()
