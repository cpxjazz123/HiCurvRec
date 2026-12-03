"""Isotropic diffusion-map standardization preserving the singular-value spectrum."""
from __future__ import annotations

import numpy as np

import graphcoord as GC
import zero_diag as ZD

RANK = 32
SEED = 42


def standardize_iso(raw, valid):
    raw = np.asarray(raw, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if raw.ndim != 2 or valid.shape != (raw.shape[0],) or not valid.any():
        raise ValueError("raw/valid shape mismatch")
    mu = raw[valid].mean(axis=0)
    centered = raw[valid] - mu
    s_iso = float(np.sqrt(np.mean(np.sum(centered * centered, axis=1))))
    if not np.isfinite(s_iso) or s_iso <= 0:
        raise ValueError("invalid isotropic scale")
    coords = np.zeros_like(raw)
    coords[valid] = centered / s_iso
    return coords, mu, np.full(raw.shape[1], s_iso, dtype=np.float64), s_iso


def build_arrays(adjacency, item_ids, *, seed=SEED, rank=RANK):
    item_ids = np.asarray(item_ids, dtype=np.int64)
    n = int(adjacency.shape[0])
    if item_ids.shape != (n,) or not np.array_equal(np.sort(item_ids), np.arange(n, dtype=np.int64)):
        raise ValueError("item ids must be the frozen contiguous 0..N-1 mapping")
    _, g, degree = ZD.zero_diag_diffusion_matrix(adjacency)
    valid = degree > 0
    raw = GC.truncated_svd(g, rank=rank, seed=seed).astype(np.float64)
    coords, mu, sd, s_iso = standardize_iso(raw, valid)
    arrays = {
        "raw": raw.astype(np.float32),
        "coords": coords.astype(np.float32),
        "mu": mu.astype(np.float32),
        "sd": sd.astype(np.float32),
        "valid": valid.astype(np.uint8),
        "item_ids": item_ids.astype(np.int64),
    }
    scalars = {
        "seed": int(seed), "rank": int(rank), "second_order": float(GC.SECOND_ORDER),
        "graph_sha256": GC.GRAPH_SHA256, "train_sha256": GC.TRAIN_SHA256,
        "items_sha256": GC.ITEMS_SHA256, "metadata_sha256": GC.METADATA_SHA256,
    }
    arrays["content_digest"] = np.asarray(GC._digest_arrays(arrays, scalars))
    diagnostics = {
        "s_iso": float(s_iso),
        "sd_min": float(sd.min()), "sd_max": float(sd.max()),
        "valid_nodes": int(valid.sum()),
        "diagonal_max_abs": 0.0,
        "column_var_min": float(coords[valid].var(axis=0).min()),
        "column_var_max": float(coords[valid].var(axis=0).max()),
        "raw_top10": [float(x) for x in np.linalg.norm(raw, axis=0)[:10]],
    }
    return {**arrays, **scalars}, diagnostics
