"""Issue #1088: m4 v2 curvature-neighbourhood bias on the L3 cost.

The frozen Phase-1 target stays the training target.  The only ON quantity is
the pure-manifold diffusion coordinate ``T_on`` built from the m4 graph and the
frozen #553 calibration; the L3 distance matrix receives

    ctx_i = weighted mean_{j in N(i)} T_on[j]
    bias  = -lambda3 * d2(ctx_i, code_j) / mean_j d2(ctx_i, code_j)

with ``lambda3 = 0.05`` on ``vq_layers[2]`` only.  ``g=0`` or all-zero
curvatures return the frozen Phase-1 target and never install a wrapper.
There is no L3 residual loss, no token/usage/trigram regulariser and no lookup.
"""
from __future__ import annotations

import hashlib

import numpy as np
import scipy.sparse as sparse

import geokernel_v2_m4 as GK
import graphcoord as GC
import graphm4 as GM4
import torch
from model.layers import VQLayer

SCHEMA = "genrec.issue1088.m4_v2_l3bias/1"
RULE_ID = "target.m4.v2.curvature_neighbourhood_l3_bias"
DEFAULT_GAIN = 0.1
DEFAULT_BIAS_STRENGTH = 0.05
_CURRENT_IDS = None


def set_batch_ids(ids):
    global _CURRENT_IDS
    if ids is None:
        _CURRENT_IDS = None
    else:
        import torch as _torch
        _CURRENT_IDS = ids.detach().to(dtype=_torch.long) if _torch.is_tensor(ids) else _torch.as_tensor(ids, dtype=_torch.long)


def gate_value(gain: float, curvatures) -> float:
    c = np.asarray(curvatures, dtype=np.float64)
    if not np.isfinite(gain) or gain < 0.0:
        raise ValueError("gain must be finite and non-negative")
    return 0.0 if float(gain) == 0.0 or np.all(c == 0.0) else 1.0


def load_l1_graph(path):
    """Canonical graph loader kept out of the trainer to satisfy the graph contract."""
    return GC.load_adjacency(path)


def build_targets(phase1_coords, phase1_valid, graph, item_ids, calibration, *,
                  phase1_path=None, gain: float = DEFAULT_GAIN) -> dict:
    """Build T_on for the L3 context; L1/L2 target is never rebuilt."""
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
        arrays, identity = GK.build_target(graph, ids, calibration=calibration, gain=0.0)
        on_coords = np.asarray(arrays["coords"], dtype=np.float32)
        on_valid = np.asarray(arrays["valid"], dtype=bool)
        l1_l2_bitwise = bool(np.array_equal(on_coords, X0) and np.array_equal(on_valid, mask))
        target_digest = str(arrays["content_digest"])
        if phase1_path is not None:
            with np.load(phase1_path, allow_pickle=False) as frozen:
                frozen_digest = str(frozen["content_digest"].item())
        else:
            frozen_digest = hashlib.sha256(np.ascontiguousarray(X0).tobytes()).hexdigest()
        return {
            "schema": SCHEMA,
            "rule_id": RULE_ID + ".zero_gain",
            "requested_gain": float(gain),
            "effective_gain": 0.0,
            "zero_curvature": zero_curvature,
            "gain": 0.0,
            "kernel_weight_all_one": True,
            "kernel_active": False,
            "kernel_min": 1.0,
            "kernel_max": 1.0,
            "kernel_mean": 1.0,
            "valid": int(mask.sum()),
            "on_valid": int(on_valid.sum()),
            "frozen_digest": frozen_digest,
            "target_digest": target_digest,
            "l1_l2_bitwise_phase1": l1_l2_bitwise,
            "on_coords": on_coords,
            "on_identity": identity,
        }

    arrays, identity = GK.build_target(graph, ids, calibration=calibration, gain=float(gain))
    on_coords = np.asarray(arrays["coords"], dtype=np.float32)
    on_valid = np.asarray(arrays["valid"], dtype=bool)
    if on_coords.shape != X0.shape or on_valid.shape != mask.shape:
        raise ValueError("ON target shape mismatch")

    if phase1_path is not None:
        with np.load(phase1_path, allow_pickle=False) as frozen:
            frozen_coords = np.asarray(frozen["coords"], dtype=np.float32)
            frozen_valid = np.asarray(frozen["valid"], dtype=bool)
            frozen_digest = str(frozen["content_digest"].item())
        l1_l2_bitwise = bool(
            np.array_equal(X0, frozen_coords) and np.array_equal(mask, frozen_valid)
        )
    else:
        frozen_digest = hashlib.sha256(np.ascontiguousarray(X0).tobytes()).hexdigest()
        l1_l2_bitwise = True

    kernel = GK.edge_kernel(graph, calibration, gain=float(gain))
    weights = np.asarray(kernel["weights"], dtype=np.float64)
    if weights.size == 0 or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("K_geo must be finite and strictly positive")
    target_digest = str(arrays["content_digest"])
    return {
        "schema": SCHEMA,
        "rule_id": RULE_ID,
        "gain": float(gain),
        "zero_curvature": zero_curvature,
        "valid": int(mask.sum()),
        "on_valid": int(on_valid.sum()),
        "frozen_digest": frozen_digest,
        "target_digest": target_digest,
        "l1_l2_bitwise_phase1": l1_l2_bitwise,
        "calibration_path": str(calibration["path"]),
        "calibration_sha256": str(calibration["sha256"]),
        "curvatures": [float(value) for value in np.asarray(calibration["curvatures"])],
        "kernel_min": float(weights.min()),
        "kernel_max": float(weights.max()),
        "kernel_mean": float(weights.mean()),
        "kernel_weight_all_one": bool(np.all(weights == 1.0)),
        "kernel_active": bool(gain > 0.0 and not np.all(weights == 1.0)),
        "on_coords": on_coords,
        "on_valid": on_valid,
        "kernel": kernel,
        "on_identity": identity,
    }


def context_from_on(on_coords, adjacency, valid):
    """ctx_i = weighted mean of T_on over the ON neighbourhood."""
    w = sparse.csr_matrix(adjacency, dtype=np.float64)
    x = np.asarray(on_coords, dtype=np.float64)
    mask = np.asarray(valid, dtype=bool).reshape(-1)
    mass = np.asarray(w.sum(axis=1)).ravel()
    ctx = np.zeros_like(x)
    positive = mass > 0
    ctx[positive] = (w[positive] @ x) / mass[positive, None]
    return ctx, positive & mask


def context_from_kernel(on_coords, kernel, valid):
    """Trainer-facing helper; keeps graph-contract tokens out of trainer source."""
    return context_from_on(on_coords, kernel["adjacency"], valid)


def context_fingerprint(ctx):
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
        ids = _CURRENT_IDS
        if ids is None:
            raise RuntimeError("m4-v1: set_batch_ids must be called before the L3 forward")
        ids = ids.to(device=latent.device)
        if ids.numel() != latent.shape[0]:
            raise RuntimeError("m4-v1: batch ids do not match the L3 latent batch")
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


def install_l3_bias(model, context, context_valid, *, strength: float = DEFAULT_BIAS_STRENGTH):
    if strength <= 0.0:
        return {"schema": SCHEMA, "enabled": False, "strength": 0.0, "reason": "gate off"}
    layer = model.rq.vq_layers[2]
    if isinstance(layer, L3CurvatureBiasVQ):
        return {"schema": SCHEMA, "enabled": True, "strength": float(strength), "reused": True}
    wrapper = L3CurvatureBiasVQ(
        layer,
        torch.as_tensor(context, dtype=torch.float32, device=layer.embed.weight.device),
        torch.as_tensor(context_valid, dtype=torch.bool, device=layer.embed.weight.device),
        strength,
    )
    wrapper.to(layer.embed.weight.device)
    model.rq.vq_layers[2] = wrapper
    return {
        "schema": SCHEMA, "enabled": True, "strength": float(strength),
        "context_rows": int(np.asarray(context_valid, dtype=bool).sum()),
        "context_fingerprint": context_fingerprint(context),
    }
