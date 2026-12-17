from __future__ import annotations

import json
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from tools.stage4_runtime import service

TEST_TMP_ROOT = Path(__file__).resolve().parents[3] / "results/research/motifgraphsid"


def _make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "results/research/motifgraphsid").mkdir(parents=True)
    (repo / "results/stage0_build_parquet_2018").mkdir(parents=True)
    return repo


def _write_arm(repo: Path, arm: str, *, candidate: bool) -> None:
    n = 12
    coords = np.zeros((n, 4), dtype=np.float32)
    coords[:, 1] = 1.0
    coords[0] = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    coords[1] = np.asarray([0.9, 0.1, 0.0, 0.0] if candidate else [-0.9, 0.1, 0.0, 0.0],
                           dtype=np.float32)
    valid = np.ones(n, dtype=np.uint8)
    item_ids = np.arange(n, dtype=np.int64)
    target_path = repo / "results/research/motifgraphsid" / f"target_{arm}.npz"
    np.savez(target_path, coords=coords, valid=valid, item_ids=item_ids,
             coord_dim=np.array(4, dtype=np.int64), target_space=np.array("tangent"),
             content_digest=np.array("digest-" + arm))
    stats_path = target_path.with_name(target_path.stem + "_stats.json")
    stats_path.write_text(json.dumps({
        "schema": "test",
        "fusion": {"training_top10": 0.5, "outer_validation_top10": 0.5},
        "coordinates": {"effective_rank": 2.0, "mean_pairwise_cos": 0.5},
    }), encoding="utf-8")
    sid_path = repo / "results/research/motifgraphsid" / f"sids_{arm}.json"
    if candidate:
        sids = {str(i): [0, 0, 0, i] for i in range(n)}
    else:
        sids = {str(i): [i, i, i, i] for i in range(n)}
    sid_path.write_text(json.dumps(sids), encoding="utf-8")
    metrics_path = repo / "results/stage2_RQ-VAE" / arm / "stage2_metrics" / "metrics.json"
    metrics_path.parent.mkdir(parents=True)
    metrics_path.write_text(json.dumps({
        "candidate": {"arm": arm},
        "run_id": "run-test",
        "sid_path": str(sid_path.resolve()),
        "artifacts": {
            "target_path": str(target_path.resolve()),
            "target_sha256": "test",
            "target_digest": "test",
        },
    }), encoding="utf-8")


def _write_events(repo: Path) -> None:
    valid_rows = pa.table({
        "history": [[0], [0], [0]],
        "target": np.asarray([1, 1, 1], dtype=np.int64),
    })
    pq.write_table(valid_rows, repo / "results/stage0_build_parquet_2018/valid.parquet")
    train_rows = pa.table({
        "history": [[0], [1], [2], [3]],
        "target": np.asarray([1, 2, 3, 4], dtype=np.int64),
    })
    pq.write_table(train_rows, repo / "results/stage0_build_parquet_2018/train.parquet")


def _run_with_repo(tmp_path: Path) -> tuple[Path, str, str]:
    repo = _make_repo(tmp_path)
    _write_arm(repo, "arm_candidate", candidate=True)
    _write_arm(repo, "arm_baseline", candidate=False)
    _write_events(repo)
    return repo, "arm_candidate", "arm_baseline"


def test_stage4_validation_paired_writes_evidence():
    base = TEST_TMP_ROOT / f"_stage4_test_{uuid.uuid4().hex}"
    base.mkdir(parents=True)
    try:
        repo, arm, baseline = _run_with_repo(base)
        result = service.stage4_validation_paired(arm, baseline, repo=repo, python=sys.executable)
        assert result["n_events"] == 3
        assert result["levels"]["top1"]["candidate_hits"] == 3
        assert result["levels"]["top1"]["baseline_hits"] == 0
        assert result["levels"]["top1"]["delta"] > 0
        assert result["levels"]["top1"]["mcnemar_p"] is not None
        assert len(result["levels"]["top1"]["bootstrap_ci95_pp"]) == 2
        out_json = Path(result["output_json"])
        out_npz = Path(result["events_npz"])
        assert out_json.is_file() and out_npz.is_file()
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        assert payload["arm"] == arm
        assert payload["baseline"] == baseline
        hits = np.load(out_npz)
        assert hits["candidate_hits"].shape == (3, 3)
        assert hits["baseline_hits"].shape == (3, 3)
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_stage4_sid_layers_reports_collision_migration_and_paired_hits():
    base = TEST_TMP_ROOT / f"_stage4_test_{uuid.uuid4().hex}"
    base.mkdir(parents=True)
    try:
        repo, arm, baseline = _run_with_repo(base)
        result = service.stage4_sid_layers(arm, baseline, repo=repo, python=sys.executable)
        assert result["items_common"] == 12
        assert result["candidate_global"]["levels"]["L1"]["distinct"] == 1
        assert result["baseline_global"]["levels"]["L1"]["distinct"] == 12
        assert result["bucket_migration"]["L1"]["same_fraction"] == 1.0 / 12.0
        assert result["validation_paired"]["levels"]["L1"]["candidate_hits"] == 3
        assert result["validation_paired"]["levels"]["L1"]["baseline_hits"] == 0
        assert Path(result["output_json"]).is_file()
        assert Path(result["events_npz"]).is_file()
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_stage4_target_geometry_reports_rank_cosine_and_overlap():
    base = TEST_TMP_ROOT / f"_stage4_test_{uuid.uuid4().hex}"
    base.mkdir(parents=True)
    try:
        repo, arm, baseline = _run_with_repo(base)
        result = service.stage4_target_geometry(arm, baseline, repo=repo, python=sys.executable)
        cand = result["candidate_geometry"]
        assert cand["items"] == 12 and cand["dim"] == 4
        assert cand["valid_fraction"] == 1.0
        assert cand["effective_rank"] is not None and cand["effective_rank"] > 0.0
        assert cand["mean_pairwise_cos"] is not None
        assert result["items_common"] == 12
        assert result["neighbor_overlap_at_10_vs_baseline"] is not None
        assert result["candidate_builder_stats"]["fusion"]["training_top10"] == 0.5
        assert result["stage3_result"] is None
        assert Path(result["output_json"]).is_file()
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_stage4_collect_combines_three_diagnostics_and_writes_bundle():
    base = TEST_TMP_ROOT / f"_stage4_test_{uuid.uuid4().hex}"
    base.mkdir(parents=True)
    try:
        repo, arm, baseline = _run_with_repo(base)
        result = service.stage4_collect(arm, baseline, repo=repo, python=sys.executable)
        assert result["schema"] == "genrec.stage4.collect/1"
        assert result["validation_paired"]["levels"]["top1"]["candidate_hits"] == 3
        assert result["sid_layers"]["candidate_global"]["levels"]["L1"]["distinct"] == 1
        assert result["target_geometry"]["candidate_geometry"]["items"] == 12
        bundle_path = Path(result["bundle_path"])
        assert bundle_path.is_file()
        assert json.loads(bundle_path.read_text(encoding="utf-8"))["schema"] == "genrec.stage4.collect/1"
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_stage4_server_lists_all_tools():
    root = Path(__file__).resolve().parents[3]
    server = root / "tools/stage4/server.py"
    messages = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                    "clientInfo": {"name": "test", "version": "1"}}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    ]
    completed = subprocess.run(
        ["/usr/bin/python3", str(server)],
        input="\n".join(json.dumps(item) for item in messages) + "\n",
        text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    replies = [json.loads(line) for line in completed.stdout.splitlines() if line.strip()]
    tools = {tool["name"] for tool in replies[1]["result"]["tools"]}
    assert tools == {
        "stage4_collect", "stage4_validation_paired",
        "stage4_sid_layers", "stage4_target_geometry",
    }
