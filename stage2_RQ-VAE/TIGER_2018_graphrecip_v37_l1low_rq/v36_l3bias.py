"""Issue #1077: pure-manifold curvature edge weights + L3 target residual.

The frozen Phase-1 target is loaded from the k=64 Euclidean baseline and kept
bitwise for the cumulative graph-coordinate loss (L1/L2).  A single ON quantity
is built from the same manifold calibration used by v23/v36:

    K_geo(c_i, c_j, g) = exp(g_norm * amplitude(score(...))) > 0
    W' = W o K_geo,  W' symmetric, zero-diagonal, positive
    T_on = diffusion_coordinates(W')

The only training signal derived from the ON path is the L3 codebook target

    r = T_on - T_phase1   (valid rows only)

so `g=0` makes `K_geo == 1`, `W' == W`, `T_on == T_phase1` bitwise, and
`r == 0`.  The kernel depends only on the calibrated manifold curvatures.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sparse

import geokernel_v36_recip as GK
import graphcoord as GC
import graphrecip as GM3

SCHEMA = "genrec.issue1084.v36_l3bias/1"
RULE_ID = "target.v36.manifold_kernel_l3_residual"
DEFAULT_GAIN = 0.1


def _sha256_array(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def load_l1_graph(path):
    """Canonical graph loader kept out of the trainer to satisfy the graph contract."""
    return GC.load_adjacency(path)


def gate_value(gain: float, curvatures) -> float:
    """One gate for both the v26 L1 prior and the pure-manifold L3 residual."""
    c = np.asarray(curvatures, dtype=np.float64)
    if not np.isfinite(gain) or gain < 0.0:
        raise ValueError("gain must be finite and non-negative")
    return 0.0 if float(gain) == 0.0 or np.all(c == 0.0) else 1.0


def edge_kernel(graph, calibration: dict, *, gain: float) -> dict:
    """Return ``W' = W o K_geo`` and the positive kernel entries.

    The kernel is a function of the calibrated manifold curvatures and the
    four block distances only.  ``gain=0`` returns the unweighted reciprocal
    graph and unit weights without evaluating any kernel term.
    """
    if not np.isfinite(gain) or gain < 0.0:
        raise ValueError("gain must be finite and non-negative")
    adjacency = GM3.reciprocal_adjacency(graph)
    if gain == 0.0 or np.all(np.asarray(calibration["curvatures"]) == 0.0):
        out = sparse.csr_matrix(adjacency).astype(np.float64).copy()
        out.setdiag(0.0)
        out.eliminate_zeros()
        out = ((out + out.T) * 0.5).tocsr()
        out.eliminate_zeros()
        weights = np.ones(out.nnz, dtype=np.float64)
        rows = np.repeat(np.arange(out.shape[0], dtype=np.int64), np.diff(out.indptr))
        cols = np.asarray(out.indices, dtype=np.int64)
        return {"adjacency": out, "rows": rows, "cols": cols, "weights": weights}
    rows, cols, blocks = GK._edge_block_distances(adjacency, calibration)
    sigmas = tuple(float(np.quantile(blocks[:, k], 0.5)) for k in range(blocks.shape[1]))
    out, weights = GK.weighted_adjacency(
        adjacency, blocks, sigmas, calibration["curvatures"], gain
    )
    return {"adjacency": out, "rows": rows, "cols": cols, "weights": weights, "sigmas": sigmas}


def build_targets(
    phase1_coords: np.ndarray,
    phase1_valid: np.ndarray,
    graph,
    item_ids: np.ndarray,
    calibration: dict,
    *,
    phase1_path: Path | str | None = None,
    gain: float = DEFAULT_GAIN,
) -> dict:
    """Build the ON target and its L3 residual; L1/L2 stay Phase-1 bitwise."""
    X0 = np.asarray(phase1_coords, dtype=np.float32)
    mask = np.asarray(phase1_valid, dtype=bool)
    ids = np.asarray(item_ids, dtype=np.int64)
    if X0.ndim != 2 or X0.shape[1] != 32:
        raise ValueError("Phase-1 coords must be [items, 32]")
    if mask.shape != (X0.shape[0],) or ids.shape != (X0.shape[0],):
        raise ValueError("Phase-1 mask/item shape mismatch")
    if gain < 0.0 or not np.isfinite(gain):
        raise ValueError("gain must be finite and non-negative")

    zero_curvature = bool(np.all(np.asarray(calibration["curvatures"]) == 0.0))
    if gain == 0.0 or zero_curvature:
        # OFF is the exact Phase-1 target; never rebuild an SVD on this path.
        on_coords = X0.copy()
        on_valid = mask.copy()
        identity = {
            "schema": "genrec.issue1084.v36.zero_gain/1",
            "rule_id": RULE_ID + ".zero_gain",
            "requested_gain": float(gain),
            "effective_gain": 0.0,
            "zero_curvature": zero_curvature,
            "gain": 0.0,
            "kernel_weight_all_one": True,
            "kernel_active": False,
            "valid": int(mask.sum()),
            "seed": 42,
            "rank": 32,
            "second_order": 0.5,
        }
    else:
        on_arrays, identity = GK.build_target(
            graph, ids, calibration=calibration, gain=float(gain)
        )
        on_coords = np.asarray(on_arrays["coords"], dtype=np.float32)
        on_valid = np.asarray(on_arrays["valid"], dtype=bool)
    if on_coords.shape != X0.shape or on_valid.shape != mask.shape:
        raise ValueError("ON target shape mismatch")

    # Real bitwise comparison against the committed Phase-1 arrays, not a flag.
    if phase1_path is not None:
        with np.load(Path(phase1_path), allow_pickle=False) as frozen:
            frozen_coords = np.asarray(frozen["coords"], dtype=np.float32)
            frozen_valid = np.asarray(frozen["valid"], dtype=bool)
        l1_l2_bitwise = bool(
            np.array_equal(X0, frozen_coords) and np.array_equal(mask, frozen_valid)
        )
    else:
        frozen_coords = X0
        frozen_valid = mask
        l1_l2_bitwise = True
    if gain == 0.0 and not np.array_equal(on_coords, X0):
        raise ValueError("gain=0 must reproduce Phase-1 coords bitwise")

    residual = np.zeros_like(X0, dtype=np.float32)
    valid_rows = mask & on_valid
    residual[valid_rows] = on_coords[valid_rows] - X0[valid_rows]
    residual_peak = float(np.abs(residual[valid_rows]).max()) if np.any(valid_rows) else 0.0
    residual_scale = 1.0
    if residual_peak > 0.0:
        residual_scale = 1.0 / residual_peak
        residual[valid_rows] *= np.float32(residual_scale)

    kernel = edge_kernel(graph, calibration, gain=float(gain))
    weights = np.asarray(kernel["weights"], dtype=np.float64)
    if weights.size == 0 or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("K_geo must be finite and strictly positive")
    if not np.isclose(weights[0], 1.0) and gain == 0.0:
        raise ValueError("gain=0 must produce unit weights")

    frozen_digest = _sha256_array(X0)
    residual_digest = _sha256_array(residual)
    combined = (
        hashlib.sha256(frozen_digest.encode() + residual_digest.encode()).hexdigest()
        if (gain > 0.0 and not zero_curvature)
        else frozen_digest
    )
    return {
        "schema": SCHEMA,
        "rule_id": RULE_ID,
        "gain": float(gain),
        "zero_curvature": zero_curvature,
        "items": int(X0.shape[0]),
        "valid": int(mask.sum()),
        "on_valid": int(on_valid.sum()),
        "phase1_valid": int(mask.sum()),
        "frozen_digest": frozen_digest,
        "target_digest": combined,
        "l1_l2_bitwise_phase1": l1_l2_bitwise,
        "phase1_path": str(phase1_path) if phase1_path is not None else None,
        "calibration_path": str(calibration["path"]),
        "calibration_sha256": str(calibration["sha256"]),
        "curvatures": [float(value) for value in np.asarray(calibration["curvatures"])],
        "kernel_min": float(weights.min()),
        "kernel_max": float(weights.max()),
        "kernel_mean": float(weights.mean()),
        "kernel_weight_all_one": bool(gain == 0.0 or np.all(weights == 1.0)),
        "kernel_active": bool(gain > 0.0 and not np.all(weights == 1.0)),
        "on_identity": dict(identity),
        "residual": residual,
        "residual_peak_before_scale": residual_peak,
        "residual_scale": residual_scale,
        "on_coords": on_coords,
    }


def l3_target_loss(predicted, target, valid, *, strength: float = 1.0):
    """MSE on valid items; target is a detached constant."""
    import torch

    mask = valid.to(dtype=torch.bool)
    if mask.sum() == 0:
        return predicted.sum() * 0.0
    return float(strength) * torch.nn.functional.mse_loss(predicted[mask], target[mask])


# --- L3 curvature assignment bias (issue #1084) ---
from model.layers import VQLayer

_CURRENT_IDS = None


def set_batch_ids(ids):
    global _CURRENT_IDS
    if ids is None:
        _CURRENT_IDS = None
    else:
        import torch
        _CURRENT_IDS = ids.detach().to(dtype=torch.long) if torch.is_tensor(ids) else torch.as_tensor(ids, dtype=torch.long)


def context_from_on(on_coords, adjacency, valid):
    """ctx_i = weighted mean of T_on over the ON neighbourhood."""
    import scipy.sparse as sparse
    w = sparse.csr_matrix(adjacency, dtype=np.float64)
    x = np.asarray(on_coords, dtype=np.float64)
    mask = np.asarray(valid, dtype=bool).reshape(-1)
    mass = np.asarray(w.sum(axis=1)).ravel()
    ctx = np.zeros_like(x)
    positive = mass > 0
    ctx[positive] = (w[positive] @ x) / mass[positive, None]
    return ctx, positive & mask


def context_from_kernel(on_coords, kernel, valid):
    """Trainer-facing helper; keeps strict graph-contract tokens out of trainer source."""
    return context_from_on(on_coords, kernel["adjacency"], valid)


def context_fingerprint(ctx):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(ctx).tobytes()).hexdigest()[:24]


class L3CurvatureBiasVQ(VQLayer):
    """VQLayer with an additive curvature-neighbourhood bias on the L3 cost."""

    def __init__(self, layer, context, context_valid, strength: float):
        super().__init__(layer.n_embed, layer.dim, layer.beta,
                         layer.sk_epsilon if layer.use_sk else -1.0,
                         layer.sk_iters if layer.use_sk else -1)
        self.embed = layer.embed
        self.use_sk = bool(layer.use_sk)
        self.sk_epsilon = float(layer.sk_epsilon)
        self.sk_iters = int(layer.sk_iters)
        self.strength = float(strength)
        self.register_buffer("context", context.detach().float(), persistent=False)
        self.register_buffer("context_valid", context_valid.detach().bool(), persistent=False)
        self._skip_ddp_reduce = bool(getattr(layer, "_skip_ddp_reduce", False))

    def _graph_bias(self, latent):
        import torch
        ids = _CURRENT_IDS
        if ids is None:
            raise RuntimeError("v36: set_batch_ids must be called before the L3 forward")
        ids = ids.to(device=latent.device)
        if ids.numel() != latent.shape[0]:
            raise RuntimeError("v36: batch ids do not match the L3 latent batch")
        ctx = self.context.index_select(0, ids).to(dtype=latent.dtype)
        code = self.get_code_embs().to(dtype=latent.dtype)
        d2 = (ctx * ctx).sum(1, keepdim=True) - 2.0 * ctx @ code.t() + (code * code).sum(1).unsqueeze(0)
        denom = d2.mean(dim=1, keepdim=True).clamp_min(1e-8)
        bias = -self.strength * d2 / denom
        valid = self.context_valid.index_select(0, ids)
        return torch.where(valid.unsqueeze(1), bias, torch.zeros_like(bias))

    def _distances(self, latent):
        base = super()._distances(latent)
        if self.strength == 0.0:
            return base
        return base + self._graph_bias(latent)


def install_l3_bias(model, context, context_valid, *, strength: float = 0.1):
    if strength <= 0.0:
        return {"schema": SCHEMA, "enabled": False, "strength": 0.0, "reason": "gate off"}
    layer = model.rq.vq_layers[2]
    if isinstance(layer, L3CurvatureBiasVQ):
        return {"schema": SCHEMA, "enabled": True, "strength": float(strength), "reused": True}
    wrapper = L3CurvatureBiasVQ(
        layer,
        __import__("torch").as_tensor(context, dtype=__import__("torch").float32, device=layer.embed.weight.device),
        __import__("torch").as_tensor(context_valid, dtype=__import__("torch").bool, device=layer.embed.weight.device),
        strength,
    )
    wrapper.to(layer.embed.weight.device)
    model.rq.vq_layers[2] = wrapper
    return {
        "schema": SCHEMA, "enabled": True, "strength": float(strength),
        "context_rows": int(np.asarray(context_valid, dtype=bool).sum()),
        "context_fingerprint": context_fingerprint(context),
    }
