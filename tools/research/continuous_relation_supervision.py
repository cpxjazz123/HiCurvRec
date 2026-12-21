"""Deterministic continuous next-item distribution similarity supervision.

The continuous relation label between two items is the Jensen-Shannon similarity
``s(i, j) = 1 - JS_2(P_i, P_j)`` with log base 2, where ``P_i`` is the empirical
next-item distribution of item ``i`` estimated from training interactions only.
Because ``JS_2`` lies in ``[0, 1]``, ``s`` is a dense continuous similarity in
``[0, 1]``.  On unit-normalized representations the cosine ``h_i . h_j`` is the
natural geometry-matched readout of that similarity (equivalently, squared
Euclidean distance is ``2 * JS_2``).  The artifact is frozen with exact array and
file hashes; no discretized cluster labels are used.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from tools.research.motif_view_contract import (
    array_fingerprint,
    save_npz_deterministic,
    sha256_file,
)

REPO = Path(__file__).resolve().parents[2]
SCHEMA = "genrec.continuous_relation_supervision/1"
SUPPORT_MIN = 10
SOURCE_SPLIT = "train"
DEFAULT_OUT_DIR = (
    REPO / "results/research/motifgraphsid/continuous_relation_supervision"
)
SIMILARITY_FILENAME = "relation_continuous_similarity.npz"
METADATA_FILENAME = "metadata.json"
MANIFEST_FILENAME = "manifest.json"


def _raw_array_sha256(array) -> str:
    contiguous = np.ascontiguousarray(array)
    return hashlib.sha256(contiguous.tobytes(order="C")).hexdigest()


def continuous_similarity_from_probabilities(
    probabilities: np.ndarray,
) -> np.ndarray:
    """Return ``1 - JS_2(P_i, P_j)`` as float32, shape ``(n, n)``."""
    prob = np.ascontiguousarray(probabilities, dtype=np.float32)
    if prob.ndim != 2 or prob.shape[0] < 2:
        raise ValueError("probabilities must be a 2-D array with >=2 rows")
    if np.any(prob < 0.0):
        raise ValueError("probabilities must be non-negative")
    if not np.allclose(prob.sum(axis=1), 1.0, atol=1e-4, rtol=0.0):
        raise ValueError("probability rows must sum to one")
    n = int(prob.shape[0])
    term = np.zeros((n, n), dtype=np.float32)
    for row in range(n):
        nonzero = np.flatnonzero(prob[row] > 0.0)
        if nonzero.size == 0:
            raise ValueError(f"zero probability row at {row}")
        left = prob[row, nonzero][:, None]
        right = prob[:, nonzero].T
        # Directed KL term KL(P_row || (P_row + P_other) / 2) in base 2.
        term[row] = (
            left * np.log2((2.0 * left) / (left + right))
        ).sum(axis=0)
    js = 0.5 * (term + term.T)
    np.fill_diagonal(js, 0.0)
    js = np.clip(js, 0.0, 1.0)
    # Explicit symmetrization makes the stored matrix bitwise symmetric.
    js = 0.5 * (js + js.T)
    similarity = np.clip(1.0 - js, 0.0, 1.0)
    similarity = 0.5 * (similarity + similarity.T)
    np.fill_diagonal(similarity, 1.0)
    return similarity.astype(np.float32)


def continuous_supervision_payload(
    *,
    item_ids: np.ndarray,
    similarity: np.ndarray,
    source_split: str,
    source_path: Path | str,
    source_sha256: str,
    support_min: int = SUPPORT_MIN,
) -> dict:
    item_arr = np.asarray(item_ids, dtype=np.int64)
    sim_arr = np.asarray(similarity, dtype=np.float32)
    if item_arr.ndim != 1 or item_arr.size < 2:
        raise ValueError("item_ids must be a 1-D array with >=2 items")
    if sim_arr.shape != (item_arr.size, item_arr.size):
        raise ValueError("similarity shape must match item_ids")
    metadata = {
        "schema": SCHEMA,
        "definition": (
            "s(i,j) = clip(1 - JS_2(P_i, P_j), 0, 1) with log base 2 over "
            "empirical training next-item distributions P_i"
        ),
        "source_split": str(source_split),
        "source_path": str(source_path),
        "source_sha256": str(source_sha256),
        "uses_only_training_interactions": str(source_split) == "train",
        "support_min": int(support_min),
        "n_items": int(item_arr.size),
        "n_pairs": int(item_arr.size * (item_arr.size - 1) // 2),
        "positive_pair_fraction": float(
            (sim_arr > 1e-6)[np.triu_indices(item_arr.size, 1)].mean()
        ),
        "similarity_array": array_fingerprint(sim_arr),
        "item_ids_array": array_fingerprint(item_arr),
    }
    return {
        "arrays": {"item_ids": item_arr, "similarity": sim_arr},
        "metadata": metadata,
    }


def save_continuous_supervision(
    out_dir: Path,
    payload: dict,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays_path = out_dir / SIMILARITY_FILENAME
    metadata_path = out_dir / METADATA_FILENAME
    manifest_path = out_dir / MANIFEST_FILENAME
    save_npz_deterministic(arrays_path, payload["arrays"])
    metadata = dict(payload["metadata"])
    metadata["file"] = {
        "path": SIMILARITY_FILENAME,
        "sha256": sha256_file(arrays_path),
        "bytes": int(arrays_path.stat().st_size),
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema": SCHEMA + ".manifest",
        "files": {
            SIMILARITY_FILENAME: {
                "sha256": sha256_file(arrays_path),
                "bytes": int(arrays_path.stat().st_size),
            },
            METADATA_FILENAME: {
                "sha256": sha256_file(metadata_path),
                "bytes": int(metadata_path.stat().st_size),
            },
        },
        "metadata": metadata,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def build_training_continuous_supervision(
    repo: Path | None = None,
    *,
    support_min: int = SUPPORT_MIN,
) -> dict:
    from tools.research.rq2_multigranularity_geometry import (
        OUT_DIR as RELATION_OUT_DIR,
        load_hierarchy,
    )
    from tools.research.rq3_revision_p0_multigranularity import (
        dense_probability_rows,
        load_transitions,
    )

    repo = Path(repo) if repo is not None else REPO
    train_path = repo / "results/stage0_build_parquet_2018/train.parquet"
    if not train_path.is_file():
        raise FileNotFoundError(f"training parquet missing: {train_path}")
    counts, support, _src, _tar = load_transitions()
    items = np.asarray(
        sorted(int(item) for item, count in support.items()
               if int(count) >= int(support_min)),
        dtype=np.int64,
    )
    hierarchy = load_hierarchy(
        Path(RELATION_OUT_DIR) / "relation_train_hierarchy.npz"
    )
    if not np.array_equal(items, hierarchy["item_ids"]):
        raise RuntimeError(
            "continuous supervision support items disagree with frozen hierarchy"
        )
    probabilities = dense_probability_rows(counts, items)
    similarity = continuous_similarity_from_probabilities(probabilities)
    payload = continuous_supervision_payload(
        item_ids=items,
        similarity=similarity,
        source_split="train",
        source_path=str(train_path.relative_to(repo)),
        source_sha256=sha256_file(train_path),
        support_min=int(support_min),
    )
    return payload


def write_training_continuous_supervision(
    out_dir: Path | None = None,
    repo: Path | None = None,
) -> dict:
    payload = build_training_continuous_supervision(repo=repo)
    target = Path(out_dir) if out_dir is not None else DEFAULT_OUT_DIR
    return save_continuous_supervision(target, payload)


def load_continuous_supervision(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as data:
        if "item_ids" not in data.files or "similarity" not in data.files:
            raise RuntimeError(
                "continuous similarity artifact lacks item_ids/similarity"
            )
        return (
            np.asarray(data["item_ids"], dtype=np.int64),
            np.asarray(data["similarity"], dtype=np.float32),
        )


def main() -> None:
    manifest = write_training_continuous_supervision()
    print(json.dumps(manifest["files"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
