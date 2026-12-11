"""Issue #1064: L3 refinement signal that leaves the v26 L1 path untouched.

The L1 wrapper, Phase 1 target and L1 cost from v26 are reused unchanged.  The
L3 VQ layer (the last level, which uses the base Sinkhorn assignment) receives a
gated graph bias: only items whose frozen-target local context is unusual get a
bias, so ordinary items keep the v26 L3 cost.  ``strength == 0`` does not
replace the L3 layer, so the v27 L3 path is the v26 path bitwise.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy import sparse

import v26_l1assign as V26
from model.layers import VQLayer

SCHEMA = "genrec.issue1064.v27_l3refine/1"
RULE_ID = "graph_prior.v27.gated_l3_refinement"
DEFAULT_STRENGTH = 0.08
GATE_SCALE = 1.0

_CURRENT_IDS = None


def _ids():
    return V26._CURRENT_IDS


def _gate(context: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Bounded [0,1] gate: unusual local target context gets more L3 bias."""
    ctx = np.asarray(context, dtype=np.float64)
    ok = np.asarray(valid, dtype=bool).reshape(-1)
    gate = np.zeros(ctx.shape[0], dtype=np.float64)
    if not ok.any():
        return gate
    disagreement = np.linalg.norm(ctx[ok], axis=1)
    median = float(np.median(disagreement))
    scale = max(median, 1e-8)
    gate[ok] = np.clip((disagreement - median) / (GATE_SCALE * scale), 0.0, 1.0)
    return gate


@dataclass(frozen=True)
class L3Identity:
    schema: str
    rule_id: str
    strength: float
    gate_scale: float
    context_rows: int
    gate_mean: float
    gate_max: float
    local_edges: int
    long_range_edges: int


class L3GraphBiasVQ(VQLayer):
    """Base last-level VQLayer with a gated graph bias on its distance matrix."""

    def __init__(self, layer: VQLayer, context: torch.Tensor, gate: torch.Tensor,
                 strength: float = DEFAULT_STRENGTH):
        super().__init__(layer.n_embed, layer.dim, layer.beta, layer.sk_epsilon, layer.sk_iters)
        self.embed = layer.embed
        self.use_sk = bool(layer.use_sk)
        self.sk_epsilon = float(layer.sk_epsilon)
        self.sk_iters = int(layer.sk_iters)
        self.strength = float(strength)
        self.register_buffer("context", context.detach().float(), persistent=False)
        self.register_buffer("gate", gate.detach().float(), persistent=False)
        self._skip_ddp_reduce = bool(getattr(layer, "_skip_ddp_reduce", False))

    def _graph_bias(self, latent: torch.Tensor) -> torch.Tensor:
        if self.strength == 0.0:
            return torch.zeros(latent.shape[0], self.n_embed, device=latent.device, dtype=latent.dtype)
        ids = _ids()
        if ids is None:
            raise RuntimeError("v27: set_batch_ids must be called before the L3 forward")
        ids = ids.to(device=latent.device)
        if ids.numel() != latent.shape[0]:
            raise RuntimeError("v27: batch ids do not match the L3 latent batch")
        ctx = self.context.index_select(0, ids).to(dtype=latent.dtype)
        code = self.get_code_embs().to(dtype=latent.dtype)
        d2 = (ctx * ctx).sum(1, keepdim=True)
        d2 = d2 - 2.0 * ctx @ code.t() + (code * code).sum(1).unsqueeze(0)
        denom = d2.mean(dim=1, keepdim=True).clamp_min(1e-8)
        gate = self.gate.index_select(0, ids).unsqueeze(1)
        return -self.strength * gate * d2 / denom

    def _distances(self, latent: torch.Tensor) -> torch.Tensor:
        base = super()._distances(latent)
        if self.strength == 0.0:
            return base
        if _ids() is None:
            return base
        return base + self._graph_bias(latent)


def l3_identity(weights: sparse.csr_matrix, gate: np.ndarray,
                strength: float = DEFAULT_STRENGTH) -> L3Identity:
    w = sparse.csr_matrix(weights).tocsr()
    local = V26.local_edge_mask(w, V26.LOCAL_TOP_K)
    g = np.asarray(gate, dtype=np.float64)
    active = g[g > 0]
    return L3Identity(
        schema=SCHEMA, rule_id=RULE_ID, strength=float(strength),
        gate_scale=float(GATE_SCALE), context_rows=int((g > 0).sum()),
        gate_mean=float(active.mean()) if active.size else 0.0,
        gate_max=float(active.max()) if active.size else 0.0,
        local_edges=int(local.nnz), long_range_edges=int(w.nnz - local.nnz),
    )


def install_l3(model, weights: sparse.csr_matrix, context, valid, *,
               strength: float = DEFAULT_STRENGTH) -> dict:
    if strength <= 0.0:
        return {"schema": SCHEMA, "enabled": False, "strength": 0.0,
                "reason": "g=0: v26 L3 path left bitwise"}
    gate = _gate(context, valid)
    layer = model.rq.vq_layers[2]
    if isinstance(layer, L3GraphBiasVQ):
        return {"schema": SCHEMA, "enabled": True, "strength": float(strength),
                "reused": True, "identity": l3_identity(weights, gate, strength).__dict__}
    wrapper = L3GraphBiasVQ(
        layer,
        torch.as_tensor(context, dtype=torch.float32, device=layer.embed.weight.device),
        torch.as_tensor(gate, dtype=torch.float32, device=layer.embed.weight.device),
        strength=strength,
    ).to(layer.embed.weight.device)
    model.rq.vq_layers[2] = wrapper
    ident = l3_identity(weights, gate, strength)
    return {"schema": SCHEMA, "enabled": True, "strength": float(strength),
            "identity": ident.__dict__, "context_rows": ident.context_rows}


def _patch_model_class():
    base = V26.RQVAE
    if base is None:
        return None
    if getattr(base, "__name__", "") == "V27RQVAE":
        return base

    class V27RQVAE(base):
        def load_state_dict(self, state, strict=True):
            result = super().load_state_dict(state, strict=strict)
            self._install_v27_l3()
            return result

        def _install_v27_l3(self):
            if getattr(self, "_v27_l3", None) is not None:
                return
            graph, weights, coords, valid = V26.default_signal()
            context, ctx_valid = V26.neighbor_context(weights, coords, valid)
            self._v27_l3 = install_l3(self, weights, context, ctx_valid,
                                      strength=DEFAULT_STRENGTH)

        def get_indices(self, embeddings, *, infer_use_sk: bool = False):
            if getattr(self, "_v27_l3", None) is not None:
                V26.set_batch_ids(torch.arange(embeddings.shape[0], dtype=torch.long,
                                               device=embeddings.device))
            return super().get_indices(embeddings, infer_use_sk=infer_use_sk)

    import model as package
    import model.model as implementation
    implementation.RQVAE = V27RQVAE
    package.RQVAE = V27RQVAE
    globals()["RQVAE"] = V27RQVAE
    return V27RQVAE


RQVAE = _patch_model_class() or None
