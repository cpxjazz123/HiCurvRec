from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from tools.research import motif_view_contract as contract
from tools.stage5_runtime import service
from tools.stage5_runtime import target_worker

ROOT = Path(__file__).resolve().parents[3]
TEST_TMP_ROOT = ROOT / "results/research/motifgraphsid"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_tiny_repo(base: Path) -> Path:
    repo = base / "repo"
    cache_dir = repo / "results/research/rq2_motif_predictive_value"
    cache_dir.mkdir(parents=True)
    train_dir = repo / "results/stage0_build_parquet_2018"
    train_dir.mkdir(parents=True)

    table = pa.table(
        {
            "user": [0, 1, 2, 3],
            "history": [[0, 1], [1, 2], [2, 3], [3, 4]],
            "target": np.asarray([1, 2, 3, 4], dtype=np.int64),
        }
    )
    train_path = train_dir / "train.parquet"
    pq.write_table(table, train_path)

    dim = int(target_worker.VIEW_DIM)
    n = 6
    rng = np.random.default_rng(7)
    base_views = rng.normal(size=(n, dim)).astype(np.float32)
    views = [
        (base_views + 0.05 * i).astype(np.float32)
        for i in range(4)
    ]
    valid = np.ones(n, dtype=np.uint8)
    cache_path = cache_dir / "rq2_dataset_cache.npz"
    np.savez(
        cache_path,
        view_p4=views[0],
        view_k13=views[1],
        view_c4=views[2],
        view_full=views[3],
        valid_p4=valid,
        valid_k13=valid,
        valid_c4=valid,
        valid_full=valid,
        catalog_ids=np.asarray([0, 1, 2, 3, 4], dtype=np.int64),
        train_anchors=np.asarray([1, 2, 3, 4], dtype=np.int64),
        train_targets=np.asarray([1, 2, 3, 4], dtype=np.int64),
        valid_anchors=np.asarray([1], dtype=np.int64),
        valid_targets=np.asarray([2], dtype=np.int64),
        test_anchors=np.asarray([1], dtype=np.int64),
        test_targets=np.asarray([2], dtype=np.int64),
    )
    metadata_path = cache_dir / "rq2_dataset_metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "schema": "genrec.rq2_motif_predictive_value.dataset/1",
                "train_sha256": _sha256(train_path),
                "view_dim": dim,
                "seed": 42,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    contract.write_views_contract(cache_path, metadata_path)
    return repo


def test_worker_repeat_generation_is_bitwise_identical_for_tiny_fixture() -> None:
    base = TEST_TMP_ROOT / f"_stage5_worker_test_{uuid.uuid4().hex}"
    base.mkdir(parents=True)
    try:
        repo = _make_tiny_repo(base)
        cache_path = repo / "results/research/rq2_motif_predictive_value/rq2_dataset_cache.npz"
        metadata_path = cache_path.with_name("rq2_dataset_metadata.json")
        targets = []
        for index in range(2):
            target_path = base / f"target_{index}.npz"
            stats_path = base / f"stats_{index}.json"
            result = target_worker.generate_target_from_repo(
                repo,
                cache_path,
                metadata_path,
                target_path,
                stats_path,
                spec="A",
                epochs=2,
                batch_size=2,
                device="cpu",
            )
            targets.append(result)
        assert targets[0]["target_sha256"] == targets[1]["target_sha256"]
        assert targets[0]["content_digest"] == targets[1]["content_digest"]
        assert targets[0]["arrays"] == targets[1]["arrays"]
        with np.load(base / "target_0.npz", allow_pickle=False) as first, np.load(
            base / "target_1.npz", allow_pickle=False
        ) as second:
            for key in ("coords", "valid", "item_ids", "candidate_weight"):
                assert np.array_equal(first[key], second[key])
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_stage5_service_generate_verify_reuse_compare_and_views() -> None:
    base = TEST_TMP_ROOT / f"_stage5_service_test_{uuid.uuid4().hex}"
    base.mkdir(parents=True)
    try:
        repo = _make_tiny_repo(base)
        views = service.stage5_canonical_views(repo=repo, python=sys.executable)
        assert views["schema"] == "genrec.stage5.canonical_views/1"
        assert views["exact_bitwise_required"] is True
        assert "view_p4" in views["arrays"]

        generated = service.stage5_generate_target(
            "A", "tiny", verify_repeat=False, rebuild=False,
            repo=repo, python=sys.executable,
        )
        assert generated["schema"] == "genrec.stage5.target_result/1"
        assert generated["spec"] == "A"
        assert generated["name"] == "tiny"
        assert generated["reused"] is False
        assert Path(generated["target_path"]).is_file()
        assert Path(generated["manifest_path"]).is_file()
        assert generated["content_digest"]

        manifest = json.loads(Path(generated["manifest_path"]).read_text(encoding="utf-8"))
        assert manifest["schema"] == "genrec.stage5.target_manifest/1"
        assert manifest["canonical_views"]["exact_bitwise_required"] is True

        reused = service.stage5_generate_target(
            "A", "tiny", verify_repeat=False, rebuild=False,
            repo=repo, python=sys.executable,
        )
        assert reused["reused"] is True
        assert reused["target_sha256"] == generated["target_sha256"]

        verified = service.stage5_verify_target("tiny", repo=repo, python=sys.executable)
        assert verified["verified"] is True
        assert verified["target_sha256"] == generated["target_sha256"]

        compared = service.stage5_compare_targets(
            generated["target_path"], generated["target_path"],
            repo=repo, python=sys.executable,
        )
        assert compared["bitwise_equal"] is True
        assert compared["keys"]["coords"]["exact_equal"] is True
        assert compared["keys"]["valid"]["exact_equal"] is True
        assert compared["keys"]["item_ids"]["exact_equal"] is True

        status = service.stage5_target_status("tiny", repo=repo, python=sys.executable)
        assert status["exists"] is True
        assert status["manifest"]["name"] == "tiny"
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_stage2_server_lists_all_tools() -> None:
    server = ROOT / "tools/stage2/server.py"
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
        "stage2_generate_target", "stage2_verify_target",
        "stage2_compare_targets", "stage2_canonical_views",
        "stage2_target_status",
    }


def test_mcp_config_registers_stage2_target_server() -> None:
    config = json.loads((ROOT / ".omp/mcp.json").read_text(encoding="utf-8"))
    assert "stage2" in config["mcpServers"]
    entry = config["mcpServers"]["stage2"]
    assert entry["args"][0].endswith("tools/stage2/server.py")
    assert entry["type"] == "stdio"
