"""Deterministic offline L=3 tag hierarchy for the Amazon-2018 item catalogue.

The Amazon-2018 ``items.parquet`` has no usable category column, so HiD-VAE's
hierarchical supervision is built from item content only:

  * level 1: K-Means over all 9,922 sentence-T5 embeddings (32 coarse classes);
  * level 2: K-Means with 4 sub-clusters inside each level-1 class (128);
  * level 3: K-Means with 4 sub-clusters inside each level-2 class (512).

No user interaction, validation or test row enters the construction.  The tag
embedding t^(l) for a class is the centroid of its member items in the same
768-d sentence space; the trainer then learns P_l to project it.  The paper
uses sentence embeddings of LLM-generated tag names; with no tag names on this
dataset the class centroid is the deterministic offline substitute, recorded in
the alignment evidence.

K-Means is seeded (42) and the cached ``.npz`` is reused, so training runs and
checkpoint reloads see one immutable hierarchy.  The cache lives in the ARM's
result directory and is not committed (binary, CLAUDE.md §46).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import sklearn
from sklearn.cluster import KMeans

TAG_LEVEL_SIZES = (32, 128, 512)
TAG_SUBCLUSTERS = 4
TAG_SEED = 42


def _kmeans(points: np.ndarray, clusters: int, seed: int) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    clusters = int(min(max(clusters, 1), len(points)))
    if clusters <= 1:
        return np.zeros(len(points), dtype=np.int64)
    model = KMeans(n_clusters=clusters, random_state=int(seed), n_init=10)
    return model.fit_predict(points).astype(np.int64, copy=False)


def build_hierarchical_tags(
    embeddings: np.ndarray,
    level_sizes: tuple[int, int, int] = TAG_LEVEL_SIZES,
    subclusters: int = TAG_SUBCLUSTERS,
    seed: int = TAG_SEED,
) -> dict:
    """Return ``labels`` [N, 3], ``centroids`` [K_l, D] and construction metadata."""
    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.ndim != 2 or len(matrix) == 0:
        raise ValueError("embeddings must be a non-empty (N, D) matrix")
    sizes = tuple(int(size) for size in level_sizes)
    if len(sizes) != 3:
        raise ValueError("HiD-VAE needs exactly three tag levels")
    if sizes[1] != sizes[0] * int(subclusters) or sizes[2] != sizes[1] * int(subclusters):
        raise ValueError("level sizes must grow by the same sub-cluster factor")

    labels = np.zeros((len(matrix), 3), dtype=np.int64)
    labels[:, 0] = _kmeans(matrix, sizes[0], seed)

    for parent in range(sizes[0]):
        rows = np.flatnonzero(labels[:, 0] == parent)
        if rows.size == 0:
            continue
        sub = _kmeans(matrix[rows], subclusters, seed + 1 + parent)
        labels[rows, 1] = parent * int(subclusters) + sub

    for parent in range(sizes[1]):
        rows = np.flatnonzero(labels[:, 1] == parent)
        if rows.size == 0:
            continue
        sub = _kmeans(matrix[rows], subclusters, seed + 1000 + parent)
        labels[rows, 2] = parent * int(subclusters) + sub

    centroids: list[np.ndarray] = []
    for level, size in enumerate(sizes):
        centroid = np.zeros((size, matrix.shape[1]), dtype=np.float32)
        for class_id in range(size):
            rows = np.flatnonzero(labels[:, level] == class_id)
            if rows.size:
                centroid[class_id] = matrix[rows].mean(axis=0)
        centroids.append(centroid)

    return {
        "labels": labels,
        "centroids": centroids,
        "metadata": {
            "schema": "genrec.hidvae.hierarchical_tags/1",
            "source": "stage1_GeneEmbedding/output_2018/sentence_t5.npy item content only",
            "items": int(len(matrix)),
            "level_sizes": list(sizes),
            "subclusters": int(subclusters),
            "seed": int(seed),
            "algorithm": "nested KMeans, n_init=10, class centroid as tag embedding",
            "sklearn_version": sklearn.__version__,
            "leakage": "no interaction, validation or test data is read",
        },
    }


def save_cache(path: Path, built: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "labels": built["labels"],
        "metadata": np.array(json.dumps(built["metadata"], sort_keys=True)),
    }
    for level, centroid in enumerate(built["centroids"]):
        payload[f"centroid_{level}"] = centroid
    np.savez(path, **payload)


def load_cache(path: Path) -> dict:
    with np.load(Path(path), allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"].item()))
        centroids = [archive[f"centroid_{level}"] for level in range(3)]
        return {
            "labels": archive["labels"],
            "centroids": centroids,
            "metadata": metadata,
        }


def load_or_build(
    cache_path: Path,
    embeddings_path: Path,
    *,
    level_sizes: tuple[int, int, int] = TAG_LEVEL_SIZES,
    subclusters: int = TAG_SUBCLUSTERS,
    seed: int = TAG_SEED,
) -> dict:
    """Load the cached hierarchy or build and persist it once (deterministic)."""
    cache_path = Path(cache_path)
    if cache_path.is_file():
        return load_cache(cache_path)
    embeddings = np.load(Path(embeddings_path)).astype(np.float32, copy=False)
    built = build_hierarchical_tags(
        embeddings, level_sizes=level_sizes, subclusters=subclusters, seed=seed)
    save_cache(cache_path, built)
    return built
