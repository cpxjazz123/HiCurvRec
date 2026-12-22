"""Stage2 launch gate: candidate recipe must match canonical TIGER baseline."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from unittest.mock import patch

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "stage2_RQ-VAE").is_dir())
BASE = ROOT / "stage2_RQ-VAE" / "baseline" / "TIGER_2018_base_cbkrevive_rq"


def _candidate_copy(base_dir: Path, destination: Path) -> Path:
    destination.mkdir(parents=True)
    shutil.copy2(base_dir / "train_rqvae.py", destination / "train_rqvae.py")
    shutil.copy2(base_dir / "train_config.py", destination / "train_config.py")
    shutil.copytree(base_dir / "config", destination / "config")
    return destination


def test_launch_recipe_accepts_exact_baseline_copy(tmp_path):
    from tools.stage2_runtime.checks import check_launch_recipe

    candidate = _candidate_copy(BASE, tmp_path / "TIGER_2018_copy_rq")
    result = check_launch_recipe(candidate, baseline=BASE)
    assert result["status"] == "PASS"
    assert result["candidate_recipe"] == result["baseline_recipe"]
    assert result["mismatched"] == {}


def test_launch_recipe_refuses_batch_and_global_batch_drift(tmp_path):
    from tools.stage2_runtime.checks import check_launch_recipe

    candidate = _candidate_copy(BASE, tmp_path / "TIGER_2018_drift_rq")
    config_path = candidate / "config" / "train_config.json"
    config = json.loads(config_path.read_text())
    config["BATCH_SIZE_PER_RANK"] = 1024
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    trainer = candidate / "train_rqvae.py"
    trainer.write_text(trainer.read_text() + "\nGLOBAL_BATCH_SIZE = 4096\n")
    result = check_launch_recipe(candidate, baseline=BASE)
    assert result["status"] == "FAIL"
    assert result["mismatched"]["BATCH_SIZE_PER_RANK"] == {"expected": 4096, "found": 1024}
    assert result["mismatched"]["GLOBAL_BATCH_SIZE"] == {"expected": 16384, "found": 4096}
    assert "BATCH_SIZE_PER_RANK" in result["detail"]


def test_stage2_start_refuses_mismatched_recipe_before_worker_spawn(tmp_path):
    from tools.stage2_runtime import service

    tree = tmp_path / "stage2_RQ-VAE" / "TIGER_2018_bad_rq"
    tree.mkdir(parents=True)
    failure = {
        "status": "FAIL", "name": "launch_recipe",
        "detail": "BATCH_SIZE_PER_RANK: candidate=1024, baseline=4096",
        "mismatched": {"BATCH_SIZE_PER_RANK": {"expected": 4096, "found": 1024}},
    }
    with patch.object(service, "assert_clean_expected_sha", return_value={"locked": True}), \
            patch.object(service, "resolve_stage2_tree", return_value=(tree, None)), \
            patch.object(service, "check_launch_recipe", return_value=failure), \
            patch.object(service, "write_stage2_worker") as worker, \
            patch.object(service.subprocess, "Popen") as spawn:
        out = service.tool_stage2_start(str(tree), expected_sha="a" * 40)
    assert out["started"] is False
    assert "training recipe mismatch" in out["refused"]
    assert out["launch_recipe"]["status"] == "FAIL"
    worker.assert_not_called()
    spawn.assert_not_called()


def test_stage2_worker_rechecks_recipe_and_refuses_without_snapshot(tmp_path):
    from tools.stage2_runtime import service

    tree = tmp_path / "stage2_RQ-VAE" / "TIGER_2018_bad_rq"
    tree.mkdir(parents=True)
    saved = []
    failure = {
        "status": "FAIL", "name": "launch_recipe",
        "detail": "BATCH_SIZE_PER_RANK: candidate=1024, baseline=4096",
        "mismatched": {"BATCH_SIZE_PER_RANK": {"expected": 4096, "found": 1024}},
    }
    with patch.object(service, "assert_clean_expected_sha", return_value={"locked": True}), \
            patch.object(service, "check_launch_recipe", return_value=failure), \
            patch.object(service, "load_state", return_value={}), \
            patch.object(service, "save_state", side_effect=lambda key, row: saved.append(dict(row))), \
            patch.object(service.subprocess, "Popen") as spawn:
        rc = service.stage2_worker_main(str(tree), {
            "state_key": "stage2__TIGER_2018_bad_rq",
            "run_id": "bad_recipe_run",
            "arm": "TIGER_2018_bad_rq",
            "python": "unused",
            "gpu_probe": {"mode": "ddp", "visible_count": 4},
            "git_commit": "a" * 40,
            "expected_sha": "a" * 40,
        })
    assert rc == 1
    spawn.assert_not_called()
    assert "training recipe mismatch" in saved[-1]["refused"]
    assert saved[-1]["launch_recipe"]["status"] == "FAIL"
    assert not (tmp_path / "results" / "stage2_RQ-VAE" / "_runs" / "bad_recipe_run").exists()
