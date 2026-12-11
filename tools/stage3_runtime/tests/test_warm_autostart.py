"""Regression: every Stage3 launch first ensures a resident warm daemon.

Renders the real harness template and checks the contract: the launcher defines
``_ensure_warm_daemon``, calls it in the parent, and returns True when a daemon is
alive (starting one when the socket is stale is exercised by the live pipeline).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
HARNESS_DIR = REPO / "results/research/_mcp_runtime"


def _load_shared():
    spec = importlib.util.spec_from_file_location(
        "genrec_shared_server", REPO / "tools/stage3_runtime/service.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["genrec_shared_server"] = module
    spec.loader.exec_module(module)
    return module


def test_harness_ensures_warm_daemon():
    shared = _load_shared()
    template = shared.HARNESS_TEMPLATE
    assert "def _ensure_warm_daemon" in template
    assert "warm daemon ready=" in template
    rendered = template.format(
        sid=str(REPO / "results/stage2_RQ-VAE/_runs/none/TIGER_2018_test_rq/result/item_sids.json"),
        variant="TIGER_2018_test_rq",
        stage3_dir=str(REPO / "stage3_T5Train"),
        result_root=str(REPO / "results/stage3_T5Train"),
        per_user_dump=True,
        repo_root=str(REPO),
    )
    HARNESS_DIR.mkdir(parents=True, exist_ok=True)
    target = HARNESS_DIR / "run_stage3_param_autostart_test.py"
    target.write_text(rendered, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("genrec_harness_autostart", target)
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    assert harness._ensure_warm_daemon(str(HARNESS_DIR / "autostart_test.log"), "ddp4") is True
