"""ReSID GAOQ tokenizer (arXiv:2602.02338v1, author code 45c1c6a2).

Faithful port of ``model/gaoq.py`` for the three-level GAOQ used by the
TIGER_2018_resid_rq arm:

* Level-1 balanced K-Means on the frozen input features;
* Level-2 balanced K-Means per Level-1 bucket, residual-centroid vs a global
  QR-orthogonal anchor via Hungarian cosine matching;
* Level-3 anchors sized by the largest ``(level1, level2)`` conflict bucket,
  with per-bucket Hungarian matching of item residuals.

The arm uses the frozen ``sentence_t5.npy`` as ``x`` (the paper's FAMAE input
is not reproducible on Amazon-2018), ``l2norm=False`` and
``use_balancedkmeans=True`` exactly as ``config/gaoq.yaml``.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans

try:  # the packaged wheel is rebuilt for numpy 2 in the project interpreter
    from k_means_constrained import KMeansConstrained
except Exception:  # pragma: no cover - import failure is surfaced at fit time
    KMeansConstrained = None

B1 = 32
B2 = 64
G2 = 64
L2NORM = False
USE_BALANCED_KMEANS = True
ANCHOR_SEED = 0


def make_kmeans(n_clusters: int, num_items: int, random_state: int = 0,
                use_balanced: bool = USE_BALANCED_KMEANS):
    """Author ``GAOQ._make_kmeans``: balanced sizes or plain scikit KMeans."""
    n_clusters = min(int(n_clusters), max(1, int(num_items)))
    if not use_balanced:
        return KMeans(n_clusters=n_clusters, n_init="auto",
                      random_state=random_state)
    if KMeansConstrained is None:
        raise RuntimeError(
            "k_means_constrained is not importable; rebuild it against this "
            "interpreter's numpy: pip install --no-build-isolation "
            "--no-binary :all: --force-reinstall k-means-constrained")
    base = int(num_items) // n_clusters
    rem = int(num_items) % n_clusters
    return KMeansConstrained(
        n_clusters=n_clusters,
        size_min=base,
        size_max=base + (1 if rem > 0 else 0),
        random_state=random_state,
        n_init=3,
    )


def match_embeddings_hungarian(A: np.ndarray, B: np.ndarray):
    """Cosine similarity + Hungarian matching, exactly as the author code."""
    A_norm = A / np.linalg.norm(A, axis=1, keepdims=True)
    B_norm = B / np.linalg.norm(B, axis=1, keepdims=True)
    S = np.dot(A_norm, B_norm.T)
    row_ind, col_ind = linear_sum_assignment(-S)
    return col_ind, S[row_ind, col_ind]


def orthogonal_anchors(dim: int, count: int, seed: int = ANCHOR_SEED) -> np.ndarray:
    """QR of ``N(0,1)^{D x count}`` with the author's global ``np.random.seed(0)``."""
    if count > dim:
        raise ValueError(f"anchor count {count} exceeds the latent dimension {dim}")
    np.random.seed(seed)
    A = np.random.normal(size=(dim, count))
    Q, _ = np.linalg.qr(A)
    return Q.T


def fit_gaoq(x: np.ndarray, b1: int = B1, b2: int = B2, g2: int = G2,
             l2norm: bool = L2NORM,
             use_balanced: bool = USE_BALANCED_KMEANS) -> dict:
    """Fit the three-level GAOQ and return centers, maps, anchors and tokens."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("GAOQ expects an (items, dim) float matrix")
    if l2norm:
        x = x / np.linalg.norm(x, axis=1, keepdims=True)
    N, D = x.shape
    if g2 > D:
        raise ValueError("g2 must not exceed the feature dimension")

    level1 = make_kmeans(b1, N, random_state=0, use_balanced=use_balanced)
    level1_labels = level1.fit_predict(x)
    level1_centers = level1.cluster_centers_

    global2_centers = orthogonal_anchors(D, g2)

    level2_ids = np.zeros(N, dtype=np.int64)
    level2_centers_per_item = np.zeros_like(x)
    level2_centers: list[np.ndarray] = []
    level2_maps_raw: list[np.ndarray] = []
    for bucket in np.unique(level1_labels):
        mask = level1_labels == bucket
        sub_x = x[mask]
        km2 = make_kmeans(b2, sub_x.shape[0], random_state=0,
                          use_balanced=use_balanced)
        sub_labels = km2.fit_predict(sub_x)
        sub_centers = km2.cluster_centers_
        level2_centers_per_item[mask] = sub_centers[sub_labels]
        mapping, _ = match_embeddings_hungarian(
            sub_centers - level1_centers[bucket], global2_centers)
        level2_ids[mask] = mapping[sub_labels]
        level2_centers.append(sub_centers)
        level2_maps_raw.append(mapping)

    unique_vals = np.unique(level2_ids)
    remap = {int(value): index for index, value in enumerate(unique_vals)}
    level2_ids = np.array([remap[int(value)] for value in level2_ids],
                          dtype=np.int64)
    level2_maps = [np.array([remap[int(value)] for value in mapping], dtype=np.int64)
                   for mapping in level2_maps_raw]

    combo_count: dict[tuple[int, int], int] = defaultdict(int)
    max_conflict = 0
    for cb1, cb2 in zip(level1_labels, level2_ids):
        key = (int(cb1), int(cb2))
        combo_count[key] += 1
        max_conflict = max(max_conflict, combo_count[key])
    b3 = max_conflict
    if b3 == 0:
        raise ValueError("no (level1, level2) bucket found")
    global3_centers = orthogonal_anchors(D, b3)

    level3_ids = np.zeros(N, dtype=np.int64)
    groups: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, (cb1, cb2) in enumerate(zip(level1_labels, level2_ids)):
        groups[(int(cb1), int(cb2))].append(index)
    for indices in groups.values():
        indices = np.asarray(indices, dtype=np.int64)
        residual = x[indices] - level2_centers_per_item[indices]
        matched, _ = match_embeddings_hungarian(residual, global3_centers)
        level3_ids[indices] = matched

    tokens = np.stack([
        level1_labels + 1,
        level2_ids + 1,
        level3_ids + 1,
    ], axis=1).astype(np.int64)

    return {
        "tokens": tokens,
        "level1_centers": level1_centers.astype(np.float64),
        "level2_centers": [centers.astype(np.float64) for centers in level2_centers],
        "level2_maps": level2_maps,
        "global2_centers": global2_centers.astype(np.float64),
        "global3_centers": global3_centers.astype(np.float64),
        "level2_centers_per_item": level2_centers_per_item,
        "b1": int(b1), "b2": int(b2), "g2": int(g2), "b3": int(b3),
        "l2norm": bool(l2norm), "use_balancedkmeans": bool(use_balanced),
        "features": x,
    }


def state_dict_from_fit(fit: dict) -> dict:
    """Flat tensor state for torch.save / export_check."""
    import torch

    state = {
        "tokens": torch.as_tensor(fit["tokens"]),
        "level1_centers": torch.as_tensor(fit["level1_centers"]),
        "global2_centers": torch.as_tensor(fit["global2_centers"]),
        "global3_centers": torch.as_tensor(fit["global3_centers"]),
        "meta_b1": torch.tensor(fit["b1"]),
        "meta_b2": torch.tensor(fit["b2"]),
        "meta_g2": torch.tensor(fit["g2"]),
        "meta_b3": torch.tensor(fit["b3"]),
        "meta_l2norm": torch.tensor(int(fit["l2norm"])),
        "meta_balanced": torch.tensor(int(fit["use_balancedkmeans"])),
    }
    for index, centers in enumerate(fit["level2_centers"]):
        state[f"level2_centers_{index}"] = torch.as_tensor(centers)
        state[f"level2_maps_{index}"] = torch.as_tensor(fit["level2_maps"][index])
    return state


def state_from_state_dict(state: dict) -> dict:
    """Inverse of :func:`state_dict_from_fit` for a loaded checkpoint."""
    import torch

    def array(value):
        return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)

    level2_centers = []
    level2_maps = []
    index = 0
    while f"level2_centers_{index}" in state:
        level2_centers.append(array(state[f"level2_centers_{index}"]).astype(np.float64))
        level2_maps.append(array(state[f"level2_maps_{index}"]).astype(np.int64))
        index += 1
    return {
        "tokens": array(state["tokens"]).astype(np.int64),
        "level1_centers": array(state["level1_centers"]).astype(np.float64),
        "level2_centers": level2_centers,
        "level2_maps": level2_maps,
        "global2_centers": array(state["global2_centers"]).astype(np.float64),
        "global3_centers": array(state["global3_centers"]).astype(np.float64),
        "b1": int(array(state["meta_b1"])),
        "b2": int(array(state["meta_b2"])),
        "g2": int(array(state["meta_g2"])),
        "b3": int(array(state["meta_b3"])),
        "l2norm": bool(int(array(state["meta_l2norm"]))),
        "use_balancedkmeans": bool(int(array(state["meta_balanced"]))),
    }


def reconstruct(fit: dict) -> np.ndarray:
    """Level-2 absolute centers as the GAOQ reconstruction (no learned decoder)."""
    return fit["level2_centers_per_item"]


def distortion(fit: dict) -> float:
    x = fit["features"]
    return float(np.mean(np.sum((x - reconstruct(fit)) ** 2, axis=1)))


def overlap_rate(codebook: np.ndarray, prior: np.ndarray, sigma2: float) -> float:
    centers = np.asarray(codebook, dtype=np.float64)
    prior = np.asarray(prior, dtype=np.float64)
    distances = ((centers[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
    kernel = np.exp(-distances / (4.0 * float(sigma2)))
    return float((prior[:, None] * prior[None, :] * kernel).sum())


def diagnostics(fit: dict) -> dict:
    """Per-level occupancy, perplexity, O_pi / K_eff with sigma2 = Var(residual)."""
    x = fit["features"]
    tokens = fit["tokens"] - 1
    level1 = fit["level1_centers"]
    level1_labels = tokens[:, 0]
    residual1 = x - level1[level1_labels]

    level2_ids = tokens[:, 1]
    used2 = np.unique(level2_ids)
    prior2 = np.array([(level2_ids == value).mean() for value in used2])
    residual2 = x - fit["level2_centers_per_item"]
    sigma2_2 = float(residual2.var(axis=0, ddof=0).mean())

    level3_ids = tokens[:, 2]
    used3 = np.unique(level3_ids)
    prior3 = np.array([(level3_ids == value).mean() for value in used3])
    residual3 = residual2  # level-3 residual uses the same level-2 centers
    sigma2_3 = float(residual3.var(axis=0, ddof=0).mean())

    levels = []
    specs = [
        (0, np.bincount(tokens[:, 0]).astype(np.float64),
         float(residual1.var(axis=0, ddof=0).mean()), level1),
        (1, np.bincount(tokens[:, 1]).astype(np.float64), sigma2_2,
         fit["global2_centers"][used2]),
        (2, np.bincount(tokens[:, 2]).astype(np.float64), sigma2_3,
         fit["global3_centers"][used3]),
    ]
    for level, counts, sigma2, codebook in specs:
        prior = counts / counts.sum()
        entropy = -float(np.sum(prior[prior > 0] * np.log(prior[prior > 0])))
        if level == 0:
            full_prior = prior
        elif level == 1:
            full_prior = prior
        else:
            full_prior = prior
        overlap = overlap_rate(codebook, full_prior, sigma2)
        levels.append({
            "level": level,
            "used_codes": int((counts > 0).sum()),
            "perplexity": float(np.exp(entropy)),
            "O_pi": overlap,
            "K_eff": float(1.0 / overlap),
            "sigma2": sigma2,
        })
    return {"levels": levels, "sigma2": "per-level residual variance"}


def collision(tokens: np.ndarray) -> float:
    triples = {tuple(int(value) for value in row[:3]) for row in np.asarray(tokens)}
    return float(1.0 - len(triples) / len(tokens))
