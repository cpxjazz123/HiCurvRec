"""Stage4: machine audit of every completed Stage3 generation.

The audit is read-only.  It walks all Stage3 generations (not just the latest),
checks the SID/checkpoint/prediction/decode-trace identity chain and writes one
JSON report per invocation under ``results/research/stage4/audits``.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "genrec.stage4.audit/1"
REPO = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "stage3_T5Train"))
from sid_namespace import raw_to_token  # noqa: E402
from tools.stage4.target_identity import (  # noqa: E402
    TargetIdentityError, check_metrics_payload, declared_target)
STAGE3_ROOT = REPO / "results/stage3_T5Train"
STAGE2_ROOT = REPO / "results/stage2_RQ-VAE"
REPORT_ROOT = REPO / "results/research/stage4/audits"

REQUIRED_FINAL = (
    "best_checkpoint", "predictions", "n_eval",
    "test_recall@5", "test_recall@10", "test_ndcg@5", "test_ndcg@10",
    "sid_path", "sid_sha256", "stage2_checkpoint", "stage2_checkpoint_sha256",
    "stage2_export_manifest", "stage2_export_manifest_sha256",
    "archive_binding", "archive_binding_sha256",
    "stage3_run_id", "stage3_checkpoint_sha256", "stage3_world_size",
    "stage3_completed_epochs", "stage3_input_config",
)
FROZEN_CONFIG = {"num_epochs": 150, "seed": 42, "beam_size": 20}
EXPECTED_BATCH = {1: (1024, 4096), 4: 1024}
TRACE_ARRAYS = ("global_row", "target_item", "target_sid", "item_rank", "hit")
PREDICTION_KEYS = ("global_row", "target_item", "target_sid", "target_rank")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _issue(issues: list[dict], check: str, status: str, detail: str) -> None:
    issues.append({"check": check, "status": status, "detail": detail})


def _file_sha(issues: list[dict], check: str, path: Path, expected: str | None) -> bool:
    if not path.is_file():
        _issue(issues, check, "MISSING", f"missing {path}")
        return False
    actual = sha256_file(path)
    if expected and actual != expected:
        _issue(issues, check, "FAIL", f"{path} sha256 {actual} != {expected}")
        return False
    return True


def _load_trace(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def _canonical(path: str | Path, repo: Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else (repo / value)


def _prediction_rows(generation: Path) -> tuple[list[dict], str | None]:
    files = sorted((generation / "predictions").glob("rank*.jsonl"))
    if not files:
        return [], "no predictions/rank*.jsonl"
    rows: list[dict] = []
    for path in files:
        with path.open(encoding="utf-8") as handle:
            rows.extend(json.loads(line) for line in handle if line.strip())
    rows.sort(key=lambda row: int(row["global_row"]))
    return rows, None


def _check_predictions(issues: list[dict], final: dict, generation: Path,
                       sid_payload: dict, checkpoint_sha: str | None) -> list[dict]:
    rows, error = _prediction_rows(generation)
    if error:
        _issue(issues, "predictions", "MISSING", error)
        return []
    n_eval = int(final["n_eval"])
    if len(rows) != n_eval:
        _issue(issues, "predictions_rows", "FAIL",
               f"{len(rows)} prediction rows != n_eval {n_eval}")
    global_rows = [int(row["global_row"]) for row in rows]
    if sorted(global_rows) != list(range(n_eval)):
        _issue(issues, "predictions_global_row", "FAIL",
               "prediction global_row does not cover 0..n_eval-1 exactly once")
    bad_sid = 0
    bad_hit = 0
    bad_ckpt = 0
    for row in rows:
        item = int(row["target_item"])
        expected = sid_payload.get(str(item))
        expected_tokens = (None if expected is None else raw_to_token(expected[:4]))
        if expected_tokens is None or tuple(int(v) for v in row["target_sid"][:4]) != expected_tokens:
            bad_sid += 1
        rank = -1 if row["target_rank"] is None else int(row["target_rank"])
        if bool(row.get("hit", rank >= 0 and rank < 10)) != (rank >= 0 and rank < 10):
            bad_hit += 1
        if checkpoint_sha and row.get("checkpoint_sha256") not in (None, checkpoint_sha):
            bad_ckpt += 1
    if bad_sid:
        _issue(issues, "prediction_sid", "FAIL",
               f"{bad_sid} prediction target_sid rows are not the token(raw+1) image of SID mapping")
    if bad_hit:
        _issue(issues, "prediction_hit", "FAIL",
               f"{bad_hit} prediction hit rows disagree with target_rank")
    if bad_ckpt:
        _issue(issues, "prediction_checkpoint", "FAIL",
               f"{bad_ckpt} prediction rows carry a different checkpoint sha256")
    return rows


def _check_shards(issues: list[dict], final: dict, generation: Path,
                  checkpoint_sha: str | None, sid_sha: str | None,
                  rows: list[dict]) -> None:
    manifest_path = generation / "decode_trace_manifest.json"
    if not manifest_path.is_file():
        _issue(issues, "trace_manifest", "FAIL", "missing decode_trace_manifest.json")
        return
    manifest = _json(manifest_path)
    world = int(manifest.get("world_size") or 0)
    if world not in (1, 4):
        _issue(issues, "trace_manifest_world_size", "FAIL", f"world_size {world} is not 1 or 4")
        return
    expected_names = [f"rank{rank}.npz" for rank in range(world)]
    shards = sorted((generation / "decode_trace_shards").glob("rank*.npz"))
    if [path.name for path in shards] != expected_names:
        _issue(issues, "trace_shards", "MISSING",
               f"expected {expected_names}, found {[path.name for path in shards]}")
        return
    hashes = {path.name: sha256_file(path) for path in shards}
    if manifest.get("shards") != hashes:
        _issue(issues, "trace_manifest_hashes", "FAIL", "manifest shard hashes disagree")
    if manifest.get("run_id") != final.get("stage3_run_id"):
        _issue(issues, "trace_manifest_run_id", "FAIL", "manifest run_id disagrees with test_final")
    if _canonical(manifest.get("generation", ""), REPO).resolve() != generation.resolve():
        _issue(issues, "trace_manifest_generation", "FAIL", "manifest generation path disagrees")
    if sid_sha and manifest.get("sid_sha256") != sid_sha:
        _issue(issues, "trace_manifest_sid", "FAIL", "manifest SID sha256 disagrees")
    if checkpoint_sha and manifest.get("checkpoint_sha256") != checkpoint_sha:
        _issue(issues, "trace_manifest_checkpoint", "FAIL", "manifest checkpoint sha256 disagrees")
    batch = (final.get("stage3_input_config") or {}).get("batch_size")
    expected = {"epochs": 150, "seed": 42, "beam_size": 20,
                "batch_size_per_rank": batch, "gradient_accumulation": 1}
    for key, value in expected.items():
        if manifest.get(key) != value:
            _issue(issues, f"trace_manifest_{key}", "FAIL",
                   f"manifest {key}={manifest.get(key)!r} != {value!r}")
    if manifest.get("global_batch_size") != batch * world:
        _issue(issues, "trace_manifest_global_batch", "FAIL",
               f"manifest global_batch_size={manifest.get('global_batch_size')!r} "
               f"!= {batch * world!r}")

    shard_rows: list[int] = []
    for rank, shard in enumerate(shards):
        data = _load_trace(shard)
        missing = [key for key in TRACE_ARRAYS if key not in data]
        if missing:
            _issue(issues, "trace_shard_arrays", "FAIL",
                   f"{shard.name} lacks {missing}")
            continue
        shard_rows.extend(int(value) for value in data["global_row"])
        identity_path = generation / "decode_trace_shards" / f"rank{rank}.identity.json"
        if not identity_path.is_file():
            _issue(issues, "trace_identity", "MISSING", f"missing {identity_path.name}")
            continue
        identity = _json(identity_path)
        batch = (final.get("stage3_input_config") or {}).get("batch_size")
        expected_identity = {
            "schema": "genrec.decode_trace.identity/1", "rank": rank,
            "run_id": final.get("stage3_run_id"), "checkpoint_sha256": checkpoint_sha,
            "sid_sha256": sid_sha, "world_size": world,
            "batch_size_per_rank": batch, "gradient_accumulation": 1,
            "global_batch_size": batch * world, "epochs": 150, "seed": 42,
            "beam_size": 20, "shard_sha256": hashes[shard.name],
        }
        for key, value in expected_identity.items():
            if identity.get(key) != value:
                _issue(issues, "trace_identity", "FAIL",
                       f"{identity_path.name} {key}={identity.get(key)!r} != {value!r}")
        if _canonical(identity.get("generation", ""), REPO).resolve() != generation.resolve():
            _issue(issues, "trace_identity_generation", "FAIL",
                   f"{identity_path.name} generation path disagrees")
    if len(shard_rows) != len(set(shard_rows)):
        _issue(issues, "trace_shard_rows", "FAIL", "duplicate global_row across trace shards")
    if rows and sorted(shard_rows) != [int(row["global_row"]) for row in rows]:
        _issue(issues, "trace_shard_rows", "FAIL", "trace shard rows disagree with predictions")


def _check_merged_trace(issues: list[dict], final: dict, generation: Path,
                        checkpoint_sha: str | None, sid_sha: str | None,
                        rows: list[dict]) -> bool:
    path = generation / "decode_trace.npz"
    if not path.is_file():
        _issue(issues, "decode_trace.npz", "MISSING", f"missing {path}")
        return False
    data = _load_trace(path)
    missing = [key for key in (*TRACE_ARRAYS, "identity_json", "summary_json") if key not in data]
    if missing:
        _issue(issues, "trace_arrays", "FAIL", f"decode_trace.npz lacks {missing}")
        return False
    try:
        identity = json.loads(str(data["identity_json"].item()))
        summary = json.loads(str(data["summary_json"].item()))
    except Exception as exc:  # noqa: BLE001 - malformed embedded JSON is a real audit failure
        _issue(issues, "trace_identity_json", "FAIL", f"embedded JSON is malformed: {exc}")
        return False
    n_eval = int(final["n_eval"])
    if identity.get("sid_sha256") != sid_sha:
        _issue(issues, "trace_identity_sid", "FAIL", "merged trace SID sha256 disagrees")
    if checkpoint_sha and identity.get("checkpoint_sha256") != checkpoint_sha:
        _issue(issues, "trace_identity_checkpoint", "FAIL", "merged trace checkpoint sha256 disagrees")
    if int(summary.get("rows", -1)) != n_eval or len(data["global_row"]) != n_eval:
        _issue(issues, "trace_rows", "FAIL",
               f"merged trace rows={summary.get('rows')!r}/{len(data['global_row'])} != {n_eval}")
    if int(summary.get("rank_mismatches", -1)) != 0:
        _issue(issues, "trace_rank_mismatches", "FAIL",
               f"merged trace rank_mismatches={summary.get('rank_mismatches')!r}")
    if abs(float(summary.get("r10", -1.0)) - float(final["test_recall@10"])) > 1e-12:
        _issue(issues, "trace_recall", "FAIL",
               f"merged trace r10={summary.get('r10')!r} != test_recall@10={final['test_recall@10']!r}")
    if rows:
        archived_rank = np.array(
            [-1 if row["target_rank"] is None else int(row["target_rank"]) for row in rows],
            dtype=np.int64)
        if not np.array_equal(data["item_rank"].astype(np.int64), archived_rank):
            _issue(issues, "trace_item_rank", "FAIL",
                   "merged item_rank does not reproduce archived target_rank")
        if not np.array_equal(
                data["target_sid"].astype(np.int64),
                np.array([list(map(int, row["target_sid"][:4])) for row in rows], dtype=np.int64)):
            _issue(issues, "trace_target_sid", "FAIL",
                   "merged target_sid disagrees with archived predictions")
    return True


def _check_metrics(issues: list[dict], final: dict, generation: Path) -> bool:
    path = generation / "training_metrics.jsonl"
    if not path.is_file():
        _issue(issues, "training_metrics", "MISSING", f"missing {path}")
        return False
    epochs: list[int] = []
    final_event = False
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("event") == "train" and "epoch" in event:
                epochs.append(int(event["epoch"]))
            if event.get("event") in ("train_end", "test"):
                final_event = True
    except Exception as exc:  # noqa: BLE001
        _issue(issues, "training_metrics", "FAIL", f"malformed metrics stream: {exc}")
        return False
    if not epochs:
        _issue(issues, "training_metrics_epochs", "FAIL", "no train epochs in the metrics stream")
    elif max(epochs) < int(final.get("stage3_completed_epochs", 150)):
        _issue(issues, "training_metrics_epochs", "FAIL",
               f"metrics stop at epoch {max(epochs)} < {final.get('stage3_completed_epochs')!r}")
    if not final_event:
        _issue(issues, "metrics_final_event", "WARN",
               "no train_end/test event in training_metrics.jsonl")
    return True


def _check_sid_metrics(issues: list[dict], final: dict, sid: Path, sid_sha: str,
                       repo: Path) -> None:
    arm = sid.parents[1].name
    if arm == "stage2_RQ-VAE":
        # Top-level Stage2 results place the arm directly below the result root;
        # immutable runs have .../_runs/<run>/<arm>/result and keep parents[1].
        arm = sid.parent.name
    record = repo / "results/stage2_RQ-VAE" / arm / "stage2_metrics" / f"{sid_sha}.json"
    if not record.is_file():
        _issue(issues, "stage2_metrics", "MISSING", f"missing {record}")
        return
    try:
        payload = _json(record)
    except Exception as exc:  # noqa: BLE001
        _issue(issues, "stage2_metrics", "FAIL", f"malformed {record}: {exc}")
        return
    if payload.get("sid_sha256") not in (None, sid_sha):
        _issue(issues, "stage2_metrics_sid", "FAIL", "stage2 metrics sid_sha256 disagrees")
    if payload.get("sid_path") and _canonical(payload["sid_path"], REPO).resolve() != sid.resolve():
        _issue(issues, "stage2_metrics_sid_path", "FAIL", "stage2 metrics sid_path disagrees")
    try:
        check_metrics_payload(payload, declared_target(arm, repo), repo)
    except TargetIdentityError as exc:
        _issue(issues, "stage2_target_identity", "FAIL", str(exc))


def audit_run(generation: Path, repo: Path | None = None) -> dict:
    repo = (repo or REPO).resolve()
    generation = generation.resolve()
    try:
        arm = generation.relative_to(repo / "results/stage3_T5Train").parts[0]
    except ValueError:
        arm = generation.parents[2].name
    rel = generation.relative_to(repo) if generation.is_relative_to(repo) else generation
    issues: list[dict] = []
    final_path = generation / "test_final.json"
    if not final_path.is_file():
        _issue(issues, "test_final", "MISSING", f"missing {final_path}")
        return {"arm": arm, "generation": str(rel), "verdict": "INCOMPLETE",
                "archive_ready": False, "issues": issues}
    try:
        final = _json(final_path)
    except Exception as exc:  # noqa: BLE001
        _issue(issues, "test_final", "FAIL", f"malformed test_final.json: {exc}")
        return {"arm": arm, "generation": str(rel), "verdict": "FAIL",
                "archive_ready": False, "issues": issues}
    for key in REQUIRED_FINAL:
        if key not in final:
            _issue(issues, "test_final_key", "MISSING", f"test_final lacks {key}")
    if not final.get("stage3_run_id") or Path(final["stage3_run_id"]).resolve() != generation:
        _issue(issues, "stage3_run_id", "FAIL", "test_final stage3_run_id does not name this generation")
    config = final.get("stage3_input_config") or {}
    for key, value in FROZEN_CONFIG.items():
        if config.get(key) != value:
            _issue(issues, f"stage3_config_{key}", "FAIL",
                   f"stage3_input_config {key}={config.get(key)!r} != {value!r}")
    world = final.get("stage3_world_size")
    expected_batch = EXPECTED_BATCH.get(world)
    allowed_batch = (expected_batch if isinstance(expected_batch, tuple)
                     else (expected_batch,) if expected_batch is not None else ())
    if allowed_batch and config.get("batch_size") not in allowed_batch:
        _issue(issues, "stage3_config_batch_size", "FAIL",
               f"stage3_input_config batch_size={config.get('batch_size')!r} "
               f"not in {list(allowed_batch)!r} for world_size={world} "
               f"({'single-gpu' if world == 1 else 'four-rank'})")
    if final.get("stage3_completed_epochs") != 150:
        _issue(issues, "stage3_completed_epochs", "FAIL",
               f"completed epochs={final.get('stage3_completed_epochs')!r} != 150")
    if final.get("stage3_world_size") not in (1, 4):
        _issue(issues, "stage3_world_size", "FAIL",
               f"world_size={final.get('stage3_world_size')!r} is not 1 or 4")

    sid = _canonical(final.get("sid_path", ""), REPO)
    sid_sha = final.get("sid_sha256")
    sid_payload: dict = {}
    if _file_sha(issues, "sid_sha256", sid, sid_sha):
        try:
            sid_payload = _json(sid)
        except Exception as exc:  # noqa: BLE001
            _issue(issues, "sid_parse", "FAIL", f"malformed SID mapping: {exc}")
        if not isinstance(sid_payload, dict) or not sid_payload:
            _issue(issues, "sid_mapping", "FAIL", "SID mapping is empty or not an object")
        else:
            bad = [key for key, value in sid_payload.items()
                   if not isinstance(value, list) or len(value) < 4]
            if bad:
                _issue(issues, "sid_mapping", "FAIL",
                       f"{len(bad)} SID entries have fewer than four codes")
        if sid_sha:
            _check_sid_metrics(issues, final, sid, sid_sha, repo)

    _file_sha(issues, "stage2_checkpoint", _canonical(final.get("stage2_checkpoint", ""), REPO),
              final.get("stage2_checkpoint_sha256"))
    _file_sha(issues, "stage2_export_manifest",
              _canonical(final.get("stage2_export_manifest", ""), REPO),
              final.get("stage2_export_manifest_sha256"))
    _file_sha(issues, "archive_binding", _canonical(final.get("archive_binding", ""), REPO),
              final.get("archive_binding_sha256"))
    checkpoint = _canonical(final.get("best_checkpoint", ""), REPO)
    checkpoint_sha = final.get("stage3_checkpoint_sha256")
    if _file_sha(issues, "stage3_checkpoint", checkpoint, checkpoint_sha):
        pass
    if not generation.joinpath("HG_Rec.log").is_file():
        _issue(issues, "training_log", "MISSING", "missing HG_Rec.log")
    else:
        text = generation.joinpath("HG_Rec.log").read_text(encoding="utf-8", errors="replace")
        if "Epoch 150/150" not in text:
            _issue(issues, "training_log", "FAIL", "HG_Rec.log does not show Epoch 150/150")
    rows = _check_predictions(issues, final, generation, sid_payload, checkpoint_sha)
    _check_shards(issues, final, generation, checkpoint_sha, sid_sha, rows)
    merged = _check_merged_trace(issues, final, generation, checkpoint_sha, sid_sha, rows)
    _check_metrics(issues, final, generation)

    if any(issue["status"] == "FAIL" for issue in issues):
        verdict = "FAIL"
    elif any(issue["status"] == "MISSING" for issue in issues):
        verdict = "INCOMPLETE"
    else:
        verdict = "PASS"
    world = final.get("stage3_world_size")
    return {
        "arm": arm,
        "generation": str(rel),
        "mode": ({1: "single-gpu", 4: "four-rank"}.get(world, "unknown")),
        "verdict": verdict,
        "archive_ready": verdict == "PASS" and not issues and merged,
        "issues": issues,
    }


def discover(repo: Path = REPO, arm: str | None = None, generation: str | None = None) -> list[Path]:
    root = repo / "results/stage3_T5Train"
    found: set[Path] = set()
    for pattern in ("*/logs/*/*/test_final.json", "*/test_final.json",
                    "*/logs/*/*/decode_trace_manifest.json", "*/logs/*/*/predictions"):
        for path in root.glob(pattern):
            found.add(path.parent if path.name != "predictions" else path.parent)
    selected = []
    for path in sorted(found):
        try:
            rel = path.relative_to(root)
        except ValueError:
            continue
        if arm and rel.parts[0] != arm:
            continue
        if generation:
            text = str(path)
            if not (text.endswith(generation) or text.endswith(generation.rstrip("/"))):
                continue
        selected.append(path)
    return selected


def audit(repo_root: Path | str | None = None, arm: str | None = None,
          generation: str | None = None, include_passing: bool = False,
          write_report: bool = True) -> dict:
    repo = Path(repo_root).resolve() if repo_root else REPO
    runs = discover(repo, arm=arm, generation=generation)
    results = [audit_run(path, repo) for path in runs]
    counts = {"PASS": 0, "INCOMPLETE": 0, "FAIL": 0}
    for result in results:
        counts[result["verdict"]] += 1
    payload = {
        "schema": SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scanned": len(results),
        "counts": counts,
        "archive_ready": sum(1 for result in results if result["archive_ready"]),
        "runs": results,
    }
    report_path = None
    if write_report:
        report_root = repo / "results/research/stage4/audits"
        report_root.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        report_path = report_root / f"audit_{stamp}.json"
        payload["report_path"] = str(report_path)
        text = json.dumps(payload, indent=2)
        report_path.write_text(text, encoding="utf-8")
        (report_root / "latest.json").write_text(text, encoding="utf-8")
    else:
        payload["report_path"] = None
    if not include_passing:
        payload["runs"] = [result for result in results if result["verdict"] != "PASS"]
    return payload
