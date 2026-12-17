"""Stage4 MCP service: read-only data collection and diagnostics.

Stage4 never launches or mutates Stage2/Stage3 training runs.  It resolves
immutable artifacts from a candidate arm and a baseline arm, runs CPU-only
diagnostic workers in genrec_env_v2, and writes reproducible JSON/NPZ evidence
under results/research/motifgraphsid/stage4/.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

from tools.mcp_shared.core import PY2, REPO

DEFAULT_BASELINE = "TIGER_2018_motifgraphsid_v3_rq"
WORKER = Path(__file__).with_name("diag_worker.py")
STAGE4_OUT_ROOT = Path("results/research/motifgraphsid/stage4")
VALID_REL = Path("results/stage0_build_parquet_2018/valid.parquet")
TRAIN_REL = Path("results/stage0_build_parquet_2018/train.parquet")


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _file_info(path: Path) -> dict:
    path = Path(path)
    return {
        "path": str(path),
        "size": int(path.stat().st_size),
        "sha256": _sha256(path),
    }


def _resolve_arm(repo: Path, arm: str) -> dict:
    metrics_dir = repo / "results/stage2_RQ-VAE" / arm / "stage2_metrics"
    metrics_files = sorted(metrics_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not metrics_files:
        raise ValueError(f"stage4: no Stage2 metrics JSON under {metrics_dir}")
    metrics_path = metrics_files[0]
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    artifacts = metrics.get("artifacts") or {}
    target_value = artifacts.get("target_path")
    if not target_value:
        target_value = ((metrics.get("target") or {}).get("path"))
    if not target_value:
        raise ValueError(f"stage4: metrics {metrics_path} has no target_path")
    target_path = Path(str(target_value))
    if not target_path.is_absolute():
        target_path = repo / target_path
    if not target_path.is_file():
        raise ValueError(f"stage4: target file does not exist: {target_path}")
    stats_path = target_path.with_name(target_path.stem + "_stats.json")
    if not stats_path.is_file():
        candidates = sorted(target_path.parent.glob(target_path.stem + "*stats*.json"))
        stats_path = candidates[0] if candidates else None
    sid_value = metrics.get("sid_path") or (metrics.get("sid") or {}).get("path")
    if sid_value:
        sid_path = Path(str(sid_value))
        if not sid_path.is_absolute():
            sid_path = repo / sid_path
    else:
        run_id = metrics.get("stage2_run_id") or metrics.get("run_id")
        if not run_id:
            raise ValueError(f"stage4: metrics {metrics_path} has neither sid_path nor run id")
        sid_path = repo / "results/stage2_RQ-VAE/_runs" / str(run_id) / arm / "result/item_sids.json"
    if not sid_path.is_file():
        raise ValueError(f"stage4: item_sids.json does not exist: {sid_path}")
    return {
        "arm": arm,
        "metrics_path": metrics_path,
        "metrics": metrics,
        "target_path": target_path,
        "stats_path": stats_path,
        "sid_path": sid_path,
        "target_sha256": _sha256(target_path),
        "sid_sha256": _sha256(sid_path),
        "metrics_sha256": _sha256(metrics_path),
    }


def _stage3_result_summary(repo: Path, arm: str) -> dict | None:
    result_root = repo / "results/research/motifgraphsid"
    if not result_root.is_dir():
        return None
    for path in sorted(result_root.glob("STAGE3_RESULT_*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if data.get("variant") != arm and data.get("arm") != arm:
            continue
        stage3_run = data.get("stage3_run") or {}
        return {
            "path": str(path),
            "sha256": _sha256(path),
            "metrics": stage3_run.get("metrics"),
            "layer_hits": stage3_run.get("layer_hits"),
            "wall_time_s": stage3_run.get("wall_time_s"),
            "stage2_run_id": (data.get("stage2_provenance") or {}).get("run_id"),
        }
    return None


def _run_worker(command: str, payload: dict, python: str | None = None,
                timeout: int = 900) -> dict:
    executable = python or PY2
    completed = subprocess.run(
        [executable, str(WORKER)],
        input=json.dumps({"command": command, "payload": payload}),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=int(timeout),
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"stage4 worker {command} failed (rc={completed.returncode}): "
            f"{completed.stderr[-4000:] or completed.stdout[-4000:]}"
        )
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f"stage4 worker {command} produced no output")
    try:
        result = json.loads(lines[-1])
    except ValueError as exc:
        raise RuntimeError(f"stage4 worker {command} produced non-JSON output: {exc}") from exc
    if isinstance(result, dict) and result.get("error"):
        raise RuntimeError(f"stage4 worker {command}: {result['error']}")
    return result


def _output_dir(repo: Path, arm: str, baseline: str, candidate: dict, base: dict) -> Path:
    def safe(value: str) -> str:
        return re.sub(r"[^A-Za-z0-9._-]+", "_", value)
    return (
        repo / STAGE4_OUT_ROOT / safe(arm) / safe(baseline)
        / f"{candidate['target_sha256'][:12]}_{base['target_sha256'][:12]}"
    )


def _artifact_info(candidate: dict, base: dict) -> dict:
    out = {}
    for label, item in (("candidate", candidate), ("baseline", base)):
        out[label] = {
            "arm": item["arm"],
            "metrics_path": str(item["metrics_path"]),
            "metrics_sha256": item["metrics_sha256"],
            "target_path": str(item["target_path"]),
            "target_sha256": item["target_sha256"],
            "stats_path": str(item["stats_path"]) if item["stats_path"] else None,
            "sid_path": str(item["sid_path"]),
            "sid_sha256": item["sid_sha256"],
        }
    return out


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n"
    path.write_text(text, encoding="utf-8")


def _common_paths(repo: Path) -> tuple[Path, Path]:
    valid_path = repo / VALID_REL
    train_path = repo / TRAIN_REL
    if not valid_path.is_file():
        raise ValueError(f"stage4: validation parquet missing: {valid_path}")
    if not train_path.is_file():
        raise ValueError(f"stage4: train parquet missing: {train_path}")
    return valid_path, train_path


def stage4_validation_paired(
    arm: str,
    baseline: str | None = None,
    *,
    repo: Path | None = None,
    python: str | None = None,
) -> dict:
    repo = Path(repo) if repo is not None else REPO
    baseline = baseline or DEFAULT_BASELINE
    candidate = _resolve_arm(repo, arm)
    base = _resolve_arm(repo, baseline)
    valid_path, train_path = _common_paths(repo)
    out_dir = _output_dir(repo, arm, baseline, candidate, base)
    out_dir.mkdir(parents=True, exist_ok=True)
    worker_payload = {
        "candidate": arm,
        "baseline": baseline,
        "candidate_target": str(candidate["target_path"]),
        "baseline_target": str(base["target_path"]),
        "valid_path": str(valid_path),
        "train_path": str(train_path),
        "output_npz": str(out_dir / "validation_paired_events.npz"),
    }
    summary = _run_worker("validation_paired", worker_payload, python=python)
    summary["arm"] = arm
    summary["baseline"] = baseline
    summary["artifacts"] = _artifact_info(candidate, base)
    summary["output_json"] = str(out_dir / "validation_paired.json")
    _write_json(Path(summary["output_json"]), summary)
    return summary


def stage4_sid_layers(
    arm: str,
    baseline: str | None = None,
    *,
    repo: Path | None = None,
    python: str | None = None,
) -> dict:
    repo = Path(repo) if repo is not None else REPO
    baseline = baseline or DEFAULT_BASELINE
    candidate = _resolve_arm(repo, arm)
    base = _resolve_arm(repo, baseline)
    valid_path, train_path = _common_paths(repo)
    out_dir = _output_dir(repo, arm, baseline, candidate, base)
    out_dir.mkdir(parents=True, exist_ok=True)
    worker_payload = {
        "candidate": arm,
        "baseline": baseline,
        "candidate_sids": str(candidate["sid_path"]),
        "baseline_sids": str(base["sid_path"]),
        "valid_path": str(valid_path),
        "train_path": str(train_path),
        "output_npz": str(out_dir / "sid_layers_events.npz"),
    }
    summary = _run_worker("sid_layers", worker_payload, python=python)
    summary["arm"] = arm
    summary["baseline"] = baseline
    summary["artifacts"] = _artifact_info(candidate, base)
    summary["output_json"] = str(out_dir / "sid_layers.json")
    _write_json(Path(summary["output_json"]), summary)
    return summary


def stage4_target_geometry(
    arm: str,
    baseline: str | None = None,
    *,
    repo: Path | None = None,
    python: str | None = None,
) -> dict:
    repo = Path(repo) if repo is not None else REPO
    baseline = baseline or DEFAULT_BASELINE
    candidate = _resolve_arm(repo, arm)
    base = _resolve_arm(repo, baseline)
    out_dir = _output_dir(repo, arm, baseline, candidate, base)
    out_dir.mkdir(parents=True, exist_ok=True)
    worker_payload = {
        "candidate": arm,
        "baseline": baseline,
        "candidate_target": str(candidate["target_path"]),
        "baseline_target": str(base["target_path"]),
        "candidate_stats": str(candidate["stats_path"]) if candidate["stats_path"] else None,
        "baseline_stats": str(base["stats_path"]) if base["stats_path"] else None,
    }
    summary = _run_worker("target_geometry", worker_payload, python=python)
    summary["arm"] = arm
    summary["baseline"] = baseline
    summary["artifacts"] = _artifact_info(candidate, base)
    summary["stage3_result"] = _stage3_result_summary(repo, arm)
    summary["output_json"] = str(out_dir / "target_geometry.json")
    _write_json(Path(summary["output_json"]), summary)
    return summary


def stage4_collect(
    arm: str,
    baseline: str | None = None,
    *,
    repo: Path | None = None,
    python: str | None = None,
) -> dict:
    repo = Path(repo) if repo is not None else REPO
    baseline = baseline or DEFAULT_BASELINE
    candidate = _resolve_arm(repo, arm)
    base = _resolve_arm(repo, baseline)
    out_dir = _output_dir(repo, arm, baseline, candidate, base)
    out_dir.mkdir(parents=True, exist_ok=True)
    validation = stage4_validation_paired(arm, baseline, repo=repo, python=python)
    sid = stage4_sid_layers(arm, baseline, repo=repo, python=python)
    geometry = stage4_target_geometry(arm, baseline, repo=repo, python=python)
    bundle = {
        "schema": "genrec.stage4.collect/1",
        "arm": arm,
        "baseline": baseline,
        "artifacts": _artifact_info(candidate, base),
        "stage3_result": _stage3_result_summary(repo, arm),
        "validation_paired": validation,
        "sid_layers": sid,
        "target_geometry": geometry,
    }
    bundle_path = out_dir / "collect.json"
    _write_json(bundle_path, bundle)
    bundle["bundle_path"] = str(bundle_path)
    bundle["bundle_sha256"] = _sha256(bundle_path)
    return bundle


TOOLS = {
    "stage4_collect": {
        "fn": stage4_collect,
        "args": {"arm": "string", "baseline": "string, optional"},
        "description": "Collect read-only Stage4 diagnostics for one arm: validation paired "
        "target hits, Stage2 SID layers/migration, and target geometry vs a baseline arm. "
        "Writes JSON/NPZ evidence under results/research/motifgraphsid/stage4/.",
    },
    "stage4_validation_paired": {
        "fn": stage4_validation_paired,
        "args": {"arm": "string", "baseline": "string, optional"},
        "description": "Paired validation-event top-k comparison of candidate vs baseline "
        "exported target coordinates, with McNemar p-values, bootstrap CIs and strata.",
    },
    "stage4_sid_layers": {
        "fn": stage4_sid_layers,
        "args": {"arm": "string", "baseline": "string, optional"},
        "description": "Stage2 SID layer/diagnostics: global and stratified collisions, "
        "bucket migration vs baseline, and paired validation SID layer hits.",
    },
    "stage4_target_geometry": {
        "fn": stage4_target_geometry,
        "args": {"arm": "string", "baseline": "string, optional"},
        "description": "Target geometry diagnostics: effective rank, pairwise cosine, norms, "
        "valid masks, builder fusion stats and neighbor overlap vs baseline.",
    },
}
