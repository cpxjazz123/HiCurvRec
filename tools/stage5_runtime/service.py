"""Stage5 MCP service: deterministic MotifGraphSID target coordinate generation.

The service runs the target worker in genrec_env_v2 with a pinned single-thread
deterministic environment, verifies the canonical motif-view cache against its
exact hash contract, and writes a reproducible target artifact plus manifest
under results/research/motifgraphsid/stage5_targets/.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import uuid
from pathlib import Path

from tools.mcp_shared.core import PY2, REPO

STAGE5_OUT_ROOT = Path("results/research/motifgraphsid/stage5_targets")
CANONICAL_CACHE_REL = Path(
    "results/research/rq2_motif_predictive_value/rq2_dataset_cache.npz"
)
CANONICAL_METADATA_REL = Path(
    "results/research/rq2_motif_predictive_value/rq2_dataset_metadata.json"
)
SUPPORTED_SPECS = {
    "A": "A",
    "v3": "A",
    "E": "E",
    "F": "F",
    "G": "G",
    "G_full": "G_full",
    "g_full": "G_full",
    "G_p4": "G_p4",
    "g_p4": "G_p4",
    "G_k13": "G_k13",
    "g_k13": "G_k13",
    "G_c4": "G_c4",
    "g_c4": "G_c4",
    "G_uniform": "G_uniform",
    "g_uniform": "G_uniform",
    "G1_uniform": "G1_uniform",
    "g1_uniform": "G1_uniform",
    "G1": "G1",
    "g1": "G1",
    "G2": "G2",
    "g2": "G2",
    "G1_G2": "G1_G2",
    "g1_g2": "G1_G2",
    "G3": "G3",
    "g3": "G3",
    "G4": "G4",
    "g4": "G4",
    "G5": "G5",
    "g5": "G5",
    "G6": "G6",
    "g6": "G6",
    "G7": "G7",
    "g7": "G7",
    "G8": "G8",
    "g8": "G8",
    "G9": "G9",
    "g9": "G9",
    "G10": "G10",
    "g10": "G10",
    "G11": "G11",
    "g11": "G11",
    "G12": "G12",
    "g12": "G12",
    "G13": "G13",
    "g13": "G13",
    "G_direct_uniform": "G_direct_uniform",
    "g_direct_uniform": "G_direct_uniform",
}
WORKER = Path(__file__).with_name("target_worker.py")
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

_DETERMINISTIC_ENV = {
    "GENREC_DETERMINISTIC": "1",
    "DETERMINISM_SEED": "42",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "PYTHONHASHSEED": "42",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _canonical_paths(repo: Path) -> tuple[Path, Path]:
    cache = repo / CANONICAL_CACHE_REL
    metadata = repo / CANONICAL_METADATA_REL
    if not cache.is_file():
        raise FileNotFoundError(f"stage5: canonical view cache missing: {cache}")
    if not metadata.is_file():
        raise FileNotFoundError(f"stage5: canonical view metadata missing: {metadata}")
    return cache, metadata


def _validate_name(name: str | None, default: str) -> str:
    value = default if name is None or str(name).strip() == "" else str(name).strip()
    if not _NAME_RE.fullmatch(value):
        raise ValueError(
            "stage5: name must match [A-Za-z0-9][A-Za-z0-9._-]{0,63}: "
            f"{value!r}"
        )
    return value


def _normalize_spec(spec: str | None) -> tuple[str, str]:
    requested = "A" if spec is None or str(spec).strip() == "" else str(spec).strip()
    lookup = requested if requested in SUPPORTED_SPECS else requested.lower()
    if lookup not in SUPPORTED_SPECS:
        raise ValueError(
            f"stage5: unsupported spec {requested!r}; "
            f"supported={sorted(SUPPORTED_SPECS)}"
        )
    return requested, SUPPORTED_SPECS[lookup]


def _run_worker(
    command: str,
    payload: dict,
    *,
    python: str | None = None,
    timeout: int = 900,
) -> dict:
    executable = python or PY2
    env = os.environ.copy()
    env.update(_DETERMINISTIC_ENV)
    completed = subprocess.run(
        [executable, str(WORKER)],
        input=json.dumps({"command": command, "payload": payload}),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=int(timeout),
        env=env,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"stage5 worker {command} failed (rc={completed.returncode}): "
            f"{completed.stderr[-4000:] or completed.stdout[-4000:]}"
        )
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f"stage5 worker {command} produced no output")
    try:
        result = json.loads(lines[-1])
    except ValueError as exc:
        raise RuntimeError(
            f"stage5 worker {command} produced non-JSON output: {exc}"
        ) from exc
    if isinstance(result, dict) and result.get("error"):
        raise RuntimeError(f"stage5 worker {command}: {result['error']}")
    return result


def stage5_canonical_views(
    *,
    repo: Path | None = None,
    python: str | None = None,
) -> dict:
    repo = Path(repo) if repo is not None else REPO
    cache, metadata = _canonical_paths(repo)
    result = _run_worker(
        "canonical_views",
        {"cache_path": str(cache), "metadata_path": str(metadata)},
        python=python,
    )
    return result


def _result_from_manifest(
    manifest: dict,
    manifest_path: Path,
    *,
    verify: dict,
    reused: bool,
) -> dict:
    return {
        "schema": "genrec.stage5.target_result/1",
        "spec": manifest["spec"],
        "canonical_spec": manifest["canonical_spec"],
        "name": manifest["name"],
        "reused": bool(reused),
        "target_path": manifest["target"]["path"],
        "stats_path": manifest["stats"]["path"],
        "manifest_path": str(manifest_path),
        "manifest_sha256": _sha256(manifest_path),
        "target_sha256": verify["target_sha256"],
        "content_digest": verify["content_digest"],
        "arrays": verify["arrays"],
        "canonical_views": manifest["canonical_views"],
        "fusion": manifest.get("fusion"),
        "coordinates": manifest.get("coordinates"),
        "coverage": manifest.get("coverage"),
        "geometry": manifest.get("geometry"),
        "attention": manifest.get("attention"),
        "relation_supervision": manifest.get("relation_supervision"),
        "candidate_weight_used": manifest.get("candidate_weight_used"),
        "candidate_weight_decay": manifest.get("candidate_weight_decay"),
        "header": manifest["target"].get("header"),
        "device": manifest.get("device"),
        "deterministic_env": manifest.get("deterministic_env"),
        "repeat_verification": manifest.get("repeat_verification"),
        "verified": True,
    }


def stage5_generate_target(
    spec: str | None = None,
    name: str | None = None,
    verify_repeat: bool = False,
    rebuild: bool = False,
    *,
    repo: Path | None = None,
    python: str | None = None,
) -> dict:
    repo = Path(repo) if repo is not None else REPO
    requested_spec, canonical_spec = _normalize_spec(spec)
    target_name = _validate_name(
        name, f"canonical_{canonical_spec.lower()}"
    )
    cache, metadata = _canonical_paths(repo)
    out_dir = repo / STAGE5_OUT_ROOT / target_name
    target_path = out_dir / "target.npz"
    stats_path = out_dir / "stats.json"
    manifest_path = out_dir / "manifest.json"

    if manifest_path.is_file() and not rebuild:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        verify = _run_worker(
            "verify",
            {
                "target_path": str(target_path),
                "stats_path": str(stats_path),
                "manifest_path": str(manifest_path),
                "cache_path": str(cache),
                "metadata_path": str(metadata),
            },
            python=python,
        )
        return _result_from_manifest(
            manifest, manifest_path, verify=verify, reused=True
        )
    if out_dir.exists() and any(out_dir.iterdir()) and not rebuild:
        raise RuntimeError(
            f"stage5: output directory exists without a valid manifest: {out_dir}; "
            "pass rebuild=True to replace it"
        )
    if rebuild and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    build_payload = {
        "repo": str(repo),
        "cache_path": str(cache),
        "metadata_path": str(metadata),
        "target_path": str(target_path),
        "stats_path": str(stats_path),
        "spec": requested_spec,
    }
    built = _run_worker("build", build_payload, python=python)
    repeat_verification = None
    if verify_repeat:
        temp_dir = out_dir.parent / f".{target_name}.repeat-{uuid.uuid4().hex}"
        temp_dir.mkdir(parents=True, exist_ok=True)
        try:
            second_payload = dict(build_payload)
            second_payload["target_path"] = str(temp_dir / "target.npz")
            second_payload["stats_path"] = str(temp_dir / "stats.json")
            second = _run_worker("build", second_payload, python=python)
            same_sha = built["target_sha256"] == second["target_sha256"]
            same_digest = built["content_digest"] == second["content_digest"]
            same_arrays = built["arrays"] == second["arrays"]
            repeat_verification = {
                "independent_processes": 2,
                "target_sha256_equal": bool(same_sha),
                "content_digest_equal": bool(same_digest),
                "arrays_equal": bool(same_arrays),
                "second_target_sha256": second["target_sha256"],
            }
            if not (same_sha and same_digest and same_arrays):
                raise RuntimeError(
                    "stage5: independent repeat build is not bitwise identical: "
                    f"{repeat_verification}"
                )
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    manifest = {
        "schema": "genrec.stage5.target_manifest/1",
        "spec": requested_spec,
        "canonical_spec": canonical_spec,
        "name": target_name,
        "canonical_views": built["canonical_views"],
        "target": {
            "path": str(target_path),
            "relative_path": str(target_path.relative_to(repo)),
            "sha256": built["target_sha256"],
            "content_digest": built["content_digest"],
            "arrays": built["arrays"],
            "header": built["header"],
        },
        "stats": {
            "path": str(stats_path),
            "relative_path": str(stats_path.relative_to(repo)),
            "sha256": _sha256(stats_path),
        },
        "fusion": built.get("fusion"),
        "coordinates": built.get("coordinates"),
        "coverage": built.get("coverage"),
        "geometry": built.get("geometry"),
        "attention": built.get("attention"),
        "relation_supervision": built.get("relation_supervision"),
        "candidate_weight_used": built.get("candidate_weight_used"),
        "candidate_weight_decay": built.get("candidate_weight_decay"),
        "device": built.get("device"),
        "deterministic_env": built.get("deterministic_env"),
        "repeat_verification": repeat_verification,
        "worker_sha256": _sha256(WORKER),
        "metadata_sha256": _sha256(metadata),
    }
    _write_json(manifest_path, manifest)
    verify = _run_worker(
        "verify",
        {
            "target_path": str(target_path),
            "stats_path": str(stats_path),
            "manifest_path": str(manifest_path),
            "cache_path": str(cache),
            "metadata_path": str(metadata),
        },
        python=python,
    )
    return _result_from_manifest(
        manifest, manifest_path, verify=verify, reused=False
    )


def _manifest_target_paths(manifest_path: Path) -> tuple[Path, Path]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    target_path = Path(manifest["target"]["path"])
    stats_path = Path(manifest["stats"]["path"])
    return target_path, stats_path


def stage5_verify_target(
    name: str,
    *,
    repo: Path | None = None,
    python: str | None = None,
) -> dict:
    repo = Path(repo) if repo is not None else REPO
    target_name = _validate_name(name, "canonical_a")
    out_dir = repo / STAGE5_OUT_ROOT / target_name
    manifest_path = out_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"stage5: manifest missing: {manifest_path}")
    target_path, stats_path = _manifest_target_paths(manifest_path)
    cache, metadata = _canonical_paths(repo)
    result = _run_worker(
        "verify",
        {
            "target_path": str(target_path),
            "stats_path": str(stats_path),
            "manifest_path": str(manifest_path),
            "cache_path": str(cache),
            "metadata_path": str(metadata),
        },
        python=python,
    )
    result["name"] = target_name
    result["manifest_sha256"] = _sha256(manifest_path)
    return result


def _resolve_repo_path(repo: Path, value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = repo / path
    return path


def stage5_compare_targets(
    left: str,
    right: str,
    *,
    repo: Path | None = None,
    python: str | None = None,
) -> dict:
    repo = Path(repo) if repo is not None else REPO
    left_path = _resolve_repo_path(repo, left)
    right_path = _resolve_repo_path(repo, right)
    return _run_worker(
        "compare",
        {"left": str(left_path), "right": str(right_path)},
        python=python,
    )


def stage5_target_status(
    name: str | None = None,
    *,
    repo: Path | None = None,
    python: str | None = None,
) -> dict:
    repo = Path(repo) if repo is not None else REPO
    root = repo / STAGE5_OUT_ROOT
    if name is not None and str(name).strip() != "":
        target_name = _validate_name(name, "canonical_a")
        manifest_path = root / target_name / "manifest.json"
        if not manifest_path.is_file():
            return {
                "schema": "genrec.stage5.target_status/1",
                "name": target_name,
                "exists": False,
                "manifest_path": str(manifest_path),
            }
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return {
            "schema": "genrec.stage5.target_status/1",
            "name": target_name,
            "exists": True,
            "manifest_path": str(manifest_path),
            "manifest_sha256": _sha256(manifest_path),
            "manifest": manifest,
        }
    targets = []
    if root.is_dir():
        for manifest_path in sorted(root.glob("*/manifest.json")):
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            targets.append(
                {
                    "name": manifest.get("name"),
                    "spec": manifest.get("spec"),
                    "target_path": (manifest.get("target") or {}).get("path"),
                    "target_sha256": (manifest.get("target") or {}).get("sha256"),
                    "content_digest": (manifest.get("target") or {}).get(
                        "content_digest"
                    ),
                    "manifest_path": str(manifest_path),
                }
            )
    return {
        "schema": "genrec.stage5.target_status/1",
        "exists": bool(targets),
        "targets": targets,
    }


TOOLS = {
    "stage2_generate_target": {
        "fn": stage5_generate_target,
        "args": {
            "spec": "string, optional",
            "name": "string, optional",
            "verify_repeat": "boolean, optional",
            "rebuild": "boolean, optional",
        },
        "description": "Generate deterministic MotifGraphSID target coordinates from "
        "the exact-hash canonical motif-view cache in a pinned single-thread "
        "environment. Supported specs: A (alias v3), E (Euclidean relation-only "
        "independent pairs), F (Euclidean relation-only same-anchor triplets), "
        "G (Euclidean continuous JS-similarity pair cosine supervision), "
        "G3 (adaptive fusion warm-started from frozen G_uniform projections: "
        "projections frozen, only attention scorers trained), "
        "G4 (G3 plus residual alpha=0.5 uniform anchor on attention weights), "
        "G5 (uniform-init joint projection+attention co-adaptation; projections unfrozen), "
        "G6 (G3 plus local top-10 JSD neighbor listwise contrastive supervision), "
        "G7 (G6 local loss normalized by log(N-1) plus G3 global Pearson correlation), "
        "G8 (G7 objective with item-shared global view weights instead of per-item scorers), "
        "G9 (G7 objective plus unit-weight KL attention anchor to uniform available views), "
        "G10 (G7 objective with per-view mean-centered attention logits), "
        "G11 (G9 KL anchor with adaptive attention gated to relation-support items), "
        "G12 (G9 attention with KL anchor mean normalized over relation-support rows), "
        "G13 (G9 attention with KL anchor mean normalized over relation-non-support rows), "
        "G_direct_uniform (direct normalized masked equal average of P4/K1,3/C4 "
        "views; no learnable projection/attention and no structural training), "
        "G_full/G_p4/G_k13/G_c4/G_uniform (RQ2 continuous supervision on one "
        "structural view or uniform three-view fusion). "
        "Optional verify_repeat runs "
        "two independent worker processes and requires bitwise-identical targets.",
    },
    "stage2_verify_target": {
        "fn": stage5_verify_target,
        "args": {"name": "string"},
        "description": "Verify a generated Stage2 target artifact against its "
        "manifest, content digest, array hashes, and canonical-view contract.",
    },
    "stage2_compare_targets": {
        "fn": stage5_compare_targets,
        "args": {"left": "string", "right": "string"},
        "description": "Bitwise compare two target-coordinate NPZ artifacts "
        "(coords, valid mask, item ids, content digest and sha256).",
    },
    "stage2_canonical_views": {
        "fn": stage5_canonical_views,
        "args": {},
        "description": "Verify the canonical motif-view cache against its exact "
        "bitwise metadata contract and return array fingerprints.",
    },
    "stage2_target_status": {
        "fn": stage5_target_status,
        "args": {"name": "string, optional"},
        "description": "Inspect one generated Stage2 target manifest or list all "
        "generated targets.",
    },
}
