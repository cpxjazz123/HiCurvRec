"""Issue #377: the pre-spawn Stage2 claim must persist the run identity.

A claim without ``run_id`` overwrites the previous generation's state and makes
``persisted_run`` blind to the run that is actually training; ``stage3_start`` then
refuses every SID as "not the current persisted Stage2 run".
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from tools.research.stage2.contract import dispatch_claim  # noqa: E402


def _claim():
    return dispatch_claim(
        run_id="stage2_0123456789abcdef",
        cmd=["torchrun", "train_rqvae.py"],
        tree=REPO / "stage2_RQ-VAE" / "TIGER_2018_letter4_rq",
        arm="TIGER_2018_letter4_rq",
        result_dir=REPO / "results" / "stage2_RQ-VAE" / "TIGER_2018_letter4_rq",
        gpu_probe={"mode": "single-gpu", "physical": ["0"]},
        logs={"run_log": "/x/run.log", "metrics": "/x/metrics.jsonl"},
    )


def test_claim_carries_the_run_identity():
    claim = _claim()
    assert claim["run_id"] == "stage2_0123456789abcdef"
    assert claim["dispatch_id"] == claim["run_id"]
    assert claim["status"] == "starting"
    assert claim["metrics"] == "/x/metrics.jsonl"
    assert claim["gpu_probe"]["mode"] == "single-gpu"


def test_persisted_run_refuses_a_state_without_run_id():
    from tools.stage2_runtime.run_workspace import persisted_run

    state = _claim()
    state.pop("run_id")
    assert persisted_run(REPO, state) is None
