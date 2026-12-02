"""Issue #435: the single deterministic mu -> residual -> fixed-centroid export.

Every consumer (the training export, the checkpoint reload and the admission
adapter) calls this function.  The arithmetic is fixed: float64 distances on the
CPU, squared Euclidean, the first minimum wins, and the centroids are used in
their saved level order; the SID keeps the fourth collision-extender slot.
"""

from __future__ import annotations

import numpy as np

LEVELS = 3
CODEBOOK = 256


def quantize_mu(mu: np.ndarray, centroids: list) -> tuple[np.ndarray, np.ndarray]:
    latent = np.asarray(mu, dtype=np.float64)
    current = latent
    codes = np.zeros((latent.shape[0], LEVELS), dtype=np.int64)
    for level in range(LEVELS):
        table = np.asarray(centroids[level], dtype=np.float64)
        dist = ((current[:, None, :] - table[None, :, :]) ** 2).sum(-1)
        idx = dist.argmin(-1)
        codes[:, level] = idx
        current = current - table[idx]
    groups = {}
    for item_id, row in enumerate(codes.tolist()):
        groups.setdefault(tuple(row), []).append(item_id)
    extended = np.zeros((codes.shape[0], LEVELS + 1), dtype=np.int64)
    extended[:, :LEVELS] = codes
    for value, item_ids in groups.items():
        for offset, item_id in enumerate(item_ids):
            extended[item_id, LEVELS] = offset
    return extended, np.asarray([len(groups)], dtype=np.int64)


def collision(extended: np.ndarray) -> float:
    triples = {tuple(row[:LEVELS]) for row in extended.tolist()}
    return 1.0 - len(triples) / max(len(extended), 1)
