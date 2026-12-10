"""Issue #1014: the Stage2 warm daemon must not initialise CUDA before forking.

The deterministic bootstrap imports torch in the resident daemon.  When it also
probes ``torch.cuda.is_available()`` the daemon holds a CUDA context, and every
forked trainer child dies at ``torch.cuda.set_device`` with
"cannot re-initialize CUDA in forked subprocess".  The daemon marks its process
with ``GENREC_WARM_DAEMON=1``; the bootstrap then keeps the CPU/Torch settings
without touching CUDA.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
DET = REPO / "tools" / "research" / "determinism"


def _bootstrap_env(**extra):
    env = {k: v for k, v in os.environ.items()
           if k not in {"PYTHONPATH", "GENREC_WARM_DAEMON", "GENREC_DETERMINISTIC"}}
    env.update({"GENREC_DETERMINISTIC": "1", "DETERMINISM_SEED": "42",
                "PYTHONPATH": str(DET)})
    env.update(extra)
    return env


def test_warm_daemon_marker_keeps_cuda_uninitialised():
    done = subprocess.run(
        [sys.executable, "-c", "import torch; print(torch.cuda.is_initialized())"],
        env=_bootstrap_env(GENREC_WARM_DAEMON="1"),
        capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().splitlines()[-1] == "False", done.stdout


def test_launcher_marks_the_daemon_environment():
    sys.path.insert(0, str(REPO))
    from tools.research.stage2 import launcher
    env = launcher.warm_daemon_env()
    assert env.get("GENREC_WARM_DAEMON") == "1"
