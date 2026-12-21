"""Exact, fail-closed contract for the frozen MotifGraphSID motif-view cache.

The cache is shared by every target-coordinate builder.  Its arrays and its
metadata are therefore one immutable artifact: loading verifies the exact
cache file sha256 and every array's dtype/shape/byte sha256 before returning
float32 views.  No norm-mean tolerance is permitted; a one-ULP change is a
contract violation because tiny view differences are amplified by 500-epoch
fusion training and residual quantization into different SIDs.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_PATH = (
    REPO / "results/research/rq2_motif_predictive_value/rq2_dataset_cache.npz"
)
DEFAULT_METADATA_PATH = (
    REPO / "results/research/rq2_motif_predictive_value/rq2_dataset_metadata.json"
)
SCHEMA = "genrec.motif_view_contract/1"

VIEW_KEYS = {
    "P4": ("view_p4", "valid_p4"),
    "K1,3": ("view_k13", "valid_k13"),
    "C4": ("view_c4", "valid_c4"),
    "full_graph": ("view_full", "valid_full"),
}

DETERMINISTIC_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "PYTHONHASHSEED": "42",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
}


def pin_deterministic_environment() -> dict[str, str]:
    """Force the pinned single-thread/deterministic subprocess environment."""
    for key, value in DETERMINISTIC_ENV.items():
        os.environ[key] = value
    return dict(DETERMINISTIC_ENV)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_fingerprint(array) -> dict:
    import numpy as np

    contiguous = np.ascontiguousarray(array)
    return {
        "shape": list(contiguous.shape),
        "dtype": contiguous.dtype.str,
        "sha256": hashlib.sha256(contiguous.tobytes(order="C")).hexdigest(),
    }


def save_npz_deterministic(path: Path, arrays: dict) -> None:
    """Write an NPZ with fixed ZIP metadata so equal arrays yield equal bytes."""
    import numpy as np

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_STORED) as archive:
        for name in sorted(arrays):
            payload = io.BytesIO()
            np.lib.format.write_array(
                payload, np.asarray(arrays[name]), allow_pickle=False
            )
            info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o600 << 16
            archive.writestr(info, payload.getvalue())


def build_views_contract(cache_path: Path) -> dict:
    import numpy as np

    cache_path = Path(cache_path)
    if not cache_path.is_file():
        raise FileNotFoundError(f"canonical view cache missing: {cache_path}")
    with np.load(cache_path, allow_pickle=False) as loaded:
        arrays = {
            key: np.asarray(loaded[key]) for key in sorted(loaded.files)
        }
    try:
        cache_display = str(cache_path.resolve().relative_to(REPO.resolve()))
    except ValueError:
        cache_display = str(cache_path)
    return {
        "schema": SCHEMA,
        "cache_path": cache_display,
        "cache_file_sha256": sha256_file(cache_path),
        "arrays": {
            key: array_fingerprint(value) for key, value in arrays.items()
        },
        "deterministic_env": dict(DETERMINISTIC_ENV),
        "exact_bitwise_required": True,
        "tolerance": None,
    }


def write_views_contract(cache_path: Path, metadata_path: Path) -> dict:
    metadata_path = Path(metadata_path)
    metadata: dict = {}
    if metadata_path.is_file():
        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not isinstance(existing, dict):
            raise ValueError(f"metadata must be a JSON object: {metadata_path}")
        metadata = dict(existing)
    contract = build_views_contract(cache_path)
    metadata["canonical_views"] = contract
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return contract


def verify_views_contract(cache_path: Path, metadata_path: Path) -> tuple[dict, dict]:
    import numpy as np

    cache_path = Path(cache_path)
    metadata_path = Path(metadata_path)
    if not cache_path.is_file():
        raise FileNotFoundError(f"canonical view cache missing: {cache_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"canonical view metadata missing: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise RuntimeError(f"canonical view metadata is not an object: {metadata_path}")
    contract = metadata.get("canonical_views")
    if not isinstance(contract, dict):
        raise RuntimeError(
            f"missing canonical_views contract in metadata: {metadata_path}"
        )
    if contract.get("schema") != SCHEMA:
        raise RuntimeError(
            f"canonical views schema mismatch: {contract.get('schema')!r} != {SCHEMA!r}"
        )
    if contract.get("exact_bitwise_required") is not True:
        raise RuntimeError("canonical views contract must require exact bitwise match")
    if contract.get("tolerance") is not None:
        raise RuntimeError("canonical views contract must not declare a tolerance")

    expected_file_sha = contract.get("cache_file_sha256")
    actual_file_sha = sha256_file(cache_path)
    if expected_file_sha and actual_file_sha != expected_file_sha:
        raise RuntimeError(
            "canonical views cache file sha256 mismatch: "
            f"expected={expected_file_sha} actual={actual_file_sha}"
        )

    expected_arrays = contract.get("arrays")
    if not isinstance(expected_arrays, dict):
        raise RuntimeError("canonical views metadata has no array fingerprints")
    with np.load(cache_path, allow_pickle=False) as loaded:
        actual_keys = set(loaded.files)
        expected_keys = set(expected_arrays)
        if actual_keys != expected_keys:
            raise RuntimeError(
                "canonical views array set mismatch: "
                f"missing={sorted(expected_keys - actual_keys)} "
                f"extra={sorted(actual_keys - expected_keys)}"
            )
        arrays: dict = {}
        for key in sorted(actual_keys):
            array = np.asarray(loaded[key])
            actual = array_fingerprint(array)
            expected = expected_arrays[key]
            if actual != expected:
                raise RuntimeError(
                    f"canonical views mismatch for {key}: "
                    f"expected={expected} actual={actual}"
                )
            arrays[key] = array
    return arrays, contract


def load_canonical_motif_views(
    cache_path: Path | None = None,
    metadata_path: Path | None = None,
) -> tuple[dict, dict]:
    import numpy as np

    cache = Path(cache_path) if cache_path is not None else DEFAULT_CACHE_PATH
    metadata = (
        Path(metadata_path) if metadata_path is not None else DEFAULT_METADATA_PATH
    )
    arrays, _contract = verify_views_contract(cache, metadata)
    views: dict = {}
    valids: dict = {}
    for name, (view_key, valid_key) in VIEW_KEYS.items():
        if view_key not in arrays or valid_key not in arrays:
            raise RuntimeError(
                f"canonical view cache lacks {name} keys {view_key}/{valid_key}"
            )
        views[name] = np.asarray(arrays[view_key], dtype=np.float32)
        valids[name] = np.asarray(arrays[valid_key], dtype=bool)
    return views, valids
