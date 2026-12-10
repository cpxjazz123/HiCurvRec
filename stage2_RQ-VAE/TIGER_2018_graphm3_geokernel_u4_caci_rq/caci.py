"""Issue #1046 U4 CACI: curvature-aware sample weights for Stage2 KMeans init.

Only the KMeans sample weights used to initialise the RQ-VAE codebooks change.
Target, graph, loss, model code and SID export are untouched. ``c=0`` or
``gamma=0`` leaves the baseline ``init_codebook`` result in place bitwise.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from sklearn.cluster import KMeans

C0 = 1.0
GAMMA = 0.5
Z_CLIP = 2.5
W_MIN = 0.5
W_MAX = 2.0
EPS = 1e-12
BLOCK = 8
RULE_ID = "curvature_atypicality.codebook_init.v1"


def is_degenerate(curvatures, gamma: float = GAMMA) -> bool:
    c = np.asarray(curvatures, dtype=np.float64)
    return float(np.abs(c).sum()) == 0.0 or float(gamma) == 0.0


def kappa(curvatures) -> float:
    c = np.asarray(curvatures, dtype=np.float64)
    norm = float(np.linalg.norm(c))
    return norm / (norm + C0)


def _units(raw, block_scales):
    raw = np.asarray(raw, dtype=np.float64)
    width = raw.shape[1] // BLOCK
    blocks = raw.reshape(raw.shape[0], width, BLOCK)
    return np.linalg.norm(blocks, axis=2) / np.asarray(block_scales, dtype=np.float64)[None, :]


def scores(raw, block_scales, valid):
    units = _units(raw, block_scales)
    valid = np.asarray(valid, dtype=bool)
    median = np.median(units[valid], axis=0) if valid.any() else np.zeros(units.shape[1])
    return np.linalg.norm(units - median[None, :], axis=1)


def robust_z(values, valid):
    values = np.asarray(values, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if not valid.any():
        return np.zeros_like(values)
    sample = values[valid]
    center = float(np.median(sample))
    q25, q75 = np.percentile(sample, [25.0, 75.0])
    scale = (float(q75) - float(q25)) / 1.349
    z = np.clip((values - center) / (scale + EPS), -Z_CLIP, Z_CLIP)
    z[~valid] = 0.0
    return z


def _normalising_scale(clipped, valid):
    sample = np.asarray(clipped, dtype=np.float64)[np.asarray(valid, dtype=bool)]
    if sample.size == 0:
        return 1.0
    if abs(float(sample.mean()) - 1.0) <= 1e-15:
        return 1.0

    def mean_at(scale):
        return float(np.clip(scale * sample, W_MIN, W_MAX).mean())

    lo, hi = 1e-9, 1e9
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if mean_at(mid) < 1.0:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


def weights_from_arrays(raw, curvatures, block_scales, valid, gamma: float = GAMMA):
    valid = np.asarray(valid, dtype=bool)
    if is_degenerate(curvatures, gamma):
        return np.ones(len(valid), dtype=np.float64), True
    z = robust_z(scores(raw, block_scales, valid), valid)
    raw_w = np.exp(kappa(curvatures) * float(gamma) * z)
    clipped = np.clip(raw_w, W_MIN, W_MAX)
    scale = _normalising_scale(clipped, valid)
    w = np.clip(scale * clipped, W_MIN, W_MAX)
    w[~valid] = 1.0
    return w, False


def weights(calibration: dict, gamma: float = GAMMA):
    return weights_from_arrays(calibration["raw"], calibration["curvatures"],
                               calibration["block_scales"], calibration["valid"], gamma)


def torch_weights(raw, curvatures, block_scales, valid, *, gamma: float = GAMMA, stats=None):
    """Differentiable pre-normalisation weight, used by the weight tests."""
    raw = torch.as_tensor(raw, dtype=torch.float64)
    curvatures = torch.as_tensor(curvatures, dtype=torch.float64)
    block_scales = torch.as_tensor(block_scales, dtype=torch.float64)
    valid = torch.as_tensor(valid, dtype=torch.bool)
    blocks = raw.reshape(raw.shape[0], raw.shape[1] // BLOCK, BLOCK)
    units = torch.linalg.vector_norm(blocks, dim=2) / block_scales.unsqueeze(0)
    if stats is None:
        with torch.no_grad():
            median = units.detach()[valid].median(dim=0).values
            sample = torch.linalg.vector_norm(units.detach() - median, dim=1)[valid]
            center = sample.median()
            scale = (torch.quantile(sample, 0.75) - torch.quantile(sample, 0.25)) / 1.349
    else:
        median, center, scale = stats
    s = torch.linalg.vector_norm(units - median.unsqueeze(0), dim=1)
    z = torch.clamp((s - center) / (scale + EPS), -Z_CLIP, Z_CLIP)
    z = torch.where(valid, z, torch.zeros_like(z))
    norm = torch.linalg.vector_norm(curvatures)
    kappa_t = norm / (norm + C0)
    return torch.clamp(torch.exp(kappa_t * float(gamma) * z), W_MIN, W_MAX)


def _fit_centers(values: np.ndarray, weights_vector, n_clusters: int):
    kmeans = KMeans(n_clusters=int(n_clusters), n_init="auto", random_state=42)
    kmeans.fit(values, sample_weight=weights_vector)
    return kmeans.cluster_centers_


def initialise(model, embeddings: torch.Tensor, calibration: dict, gamma: float = GAMMA,
               item_ids=None) -> dict:
    """Overwrite the model codebooks with curvature-weighted KMeans centres."""
    try:
        layers = model.rq.vq_layers
    except AttributeError as exc:
        raise RuntimeError("model codebook cannot be overwritten without touching model code") from exc
    for layer in layers:
        if not hasattr(layer, "_copy_init_embed") or not hasattr(layer, "_distances"):
            raise RuntimeError("model codebook cannot be overwritten without touching model code")
    w, degenerate = weights(calibration, gamma)
    if item_ids is not None:
        index = np.asarray(item_ids, dtype=np.int64)
        if index.ndim != 1 or index.size != embeddings.shape[0] or index.min() < 0 or index.max() >= len(w):
            raise ValueError("CACI item ids do not align with the embeddings and calibration")
        w = w[index]
    if degenerate:
        return {"degenerate": True, "weights": None, "levels": []}
    device = embeddings.device
    with torch.no_grad():
        residual = model.encoder(embeddings).detach().cpu().numpy()
    levels = []
    for layer in layers:
        centers = _fit_centers(residual, w, layer.n_embed)
        centers_t = torch.tensor(centers, dtype=torch.float32, device=device)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.broadcast(centers_t, 0)
        layer._copy_init_embed(centers_t.clone())
        with torch.no_grad():
            latent = torch.tensor(residual, dtype=torch.float32, device=device)
            indices = torch.argmin(layer._distances(latent), dim=-1).view(*latent.shape[:-1])
            residual = (latent - layer.embed_code(indices)).detach().cpu().numpy()
        levels.append({"centers": int(centers_t.shape[0]), "dim": int(centers_t.shape[1]),
                       "finite": bool(torch.isfinite(centers_t).all())})
    return {"degenerate": False, "weights": w, "levels": levels}


def apply_initial_codebook(model, embeddings: torch.Tensor, calibration: dict,
                           gamma: float = GAMMA, item_ids=None) -> dict:
    """Trainer entry point. Degenerate curvature keeps the baseline codebooks."""
    if is_degenerate(calibration["curvatures"], gamma):
        return {"degenerate": True, "weights": None, "levels": []}
    return initialise(model, embeddings, calibration, gamma, item_ids)
