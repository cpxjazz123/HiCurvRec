"""Issue #1148: frozen-L1 + residual-stream wiring for the v60 shape mode.

L1 is always produced by the frozen Phase-1 encoder/codebook.  The trainable
model only encodes the residual stream and owns L2/L3.  The shape readout reads
the residual, so no gradient can reach the frozen L1 path.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch
import torch.nn as nn

from model import RQVAE

def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if (candidate / 'stage2_RQ-VAE').is_dir() and (candidate / 'results').is_dir():
            return candidate
    raise FileNotFoundError('repository root not found')


PHASE1_CKPT = _repo_root() / 'results/stage2_RQ-VAE/_runs/stage2_e470cad7baa2487290563e27dc69d40d/TIGER_2018_graphrecip_k64_base_rq/result/rqvae_best.pth'
PHASE1_SHA256 = 'd4b70223096cfb1cdbf559faaf9aa588d20685da75421efb2ac19329f063439a'


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_phase1(config, in_dim: int, device: torch.device) -> RQVAE:
    if sha256(PHASE1_CKPT) != PHASE1_SHA256:
        raise ValueError('Phase-1 checkpoint sha256 mismatch')
    payload = torch.load(PHASE1_CKPT, map_location='cpu', weights_only=False)
    state = payload['state_dict']
    model = RQVAE(config, in_dim=int(in_dim))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ValueError(f'Phase-1 state mismatch: missing={missing} unexpected={unexpected}')
    model.to(device)
    model.eval()
    # L1 is inference-only on every rank; skip the distributed code-count reduction.
    model.rq.vq_layers[0]._skip_ddp_reduce = True
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def load_trainable(config, in_dim: int, device: torch.device) -> RQVAE:
    if sha256(PHASE1_CKPT) != PHASE1_SHA256:
        raise ValueError('Phase-1 checkpoint sha256 mismatch')
    payload = torch.load(PHASE1_CKPT, map_location='cpu', weights_only=False)
    model = RQVAE(config, in_dim=int(in_dim))
    missing, unexpected = model.load_state_dict(payload['state_dict'], strict=False)
    if missing or unexpected:
        raise ValueError(f'Phase-1 state mismatch: missing={missing} unexpected={unexpected}')
    model.to(device)
    return model


def frozen_l1(phase1: RQVAE, embeddings: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """L1 quantized vector and token from the frozen Phase-1 path (no grad)."""
    with torch.no_grad():
        z0 = phase1.encoder(embeddings)
        q1, _, _, tokens = phase1.rq.vq_layers[0](z0, infer_use_sk=False)
    return q1.detach(), tokens.detach()


def residual_quantize(trainable: RQVAE, residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize the residual with trainable L2/L3 only; return q2+q3, loss, tokens."""
    q2, l2, _, t2 = trainable.rq.vq_layers[1](residual)
    r2 = residual - q2
    q3, l3, _, t3 = trainable.rq.vq_layers[2](r2)
    return q2 + q3, 0.5 * (l2 + l3), torch.stack([t2, t3], dim=1)


def forward_v60(trainable: RQVAE, phase1: RQVAE, embeddings: torch.Tensor):
    """Trainable residual path: z -> r=z-q1 -> L2/L3 -> decode(q1+q2+q3)."""
    z = trainable.encoder(embeddings)
    q1, l1_tokens = frozen_l1(phase1, embeddings)
    residual = z - q1
    q_res, quant_loss, res_tokens = residual_quantize(trainable, residual)
    quantized = q1 + q_res
    reconstructed = trainable.decoder(quantized)
    return {
        'reconstructed': reconstructed,
        'quant_loss': quant_loss,
        'residual': residual,
        'quantized_residual': q_res,
        'l1_tokens': l1_tokens,
        'l2l3_tokens': res_tokens,
    }


def residual_stream(trainable: RQVAE, phase1: RQVAE, embeddings: torch.Tensor) -> torch.Tensor:
    """z - q1 for the full item set, detached for a full-component P0 mean."""
    with torch.no_grad():
        z = trainable.encoder(embeddings)
        q1, _ = frozen_l1(phase1, embeddings)
    return (z - q1).detach()


def encode_tokens(trainable: RQVAE, phase1: RQVAE, embeddings: torch.Tensor) -> torch.Tensor:
    """Full 3-level token sequence with frozen L1 and trainable L2/L3."""
    with torch.no_grad():
        result = forward_v60(trainable, phase1, embeddings)
    return torch.cat([result['l1_tokens'].view(-1, 1), result['l2l3_tokens']], dim=1)


def build_head(input_dim: int = 32) -> nn.Linear:
    head = nn.Linear(int(input_dim), 32, bias=True)
    nn.init.xavier_normal_(head.weight)
    nn.init.zeros_(head.bias)
    return head


def frozen_residual(phase1: RQVAE, embeddings: torch.Tensor) -> torch.Tensor:
    """Phase-1 residual r0 = z0 - q1; detached and never updated."""
    with torch.no_grad():
        z0 = phase1.encoder(embeddings)
        q1, _ = frozen_l1(phase1, embeddings)
        return (z0 - q1).detach()


def build_frozen_delta(phase1: RQVAE, embeddings: torch.Tensor, shape: dict,
                       item_arm, permuted_u) -> dict:
    """Build the external frozen true/permuted Delta targets from Phase-1 r0."""
    import shape_mode as SM
    r0 = frozen_residual(phase1, embeddings)
    arm = torch.as_tensor(item_arm, dtype=torch.bool, device=r0.device)
    true = SM.delta_target(r0, shape, dtype=torch.float64).detach()
    perm = SM.delta_target(r0, shape, u_override=permuted_u, dtype=torch.float64).detach()
    selected = torch.where(arm[:, None], perm, true).detach()
    return {'r0': r0, 'true': true, 'permuted': perm, 'selected': selected}


def direction_cosine(head, residual, target, valid) -> float:
    """cos(grad_r L_aux, -r); values near 1 mean a pure contraction direction."""
    import shape_mode as SM
    r = residual.detach().clone().requires_grad_(True)
    loss = SM.shape_loss(head, r, target, valid, weight=1.0)
    grad = torch.autograd.grad(loss, r, create_graph=False)[0]
    dot = float((grad * (-r)).sum().detach())
    den = float((grad.norm() * r.norm()).detach())
    return 0.0 if den <= 1e-12 else dot / den


def direction_gate(cos: float, *, max_abs: float = 0.9) -> bool:
    """True only when |cos| < max_abs; a pure contraction at -1 is rejected."""
    return bool(abs(float(cos)) < float(max_abs))


def collapse_gate(live_residual, frozen_residual_tensor, *, min_ratio: float = 0.7) -> dict:
    """Future-run gate: mean||r|| >= min_ratio * mean||r0||."""
    live = float(live_residual.detach().norm(dim=1).mean())
    base = float(frozen_residual_tensor.detach().norm(dim=1).mean())
    ratio = live / base if base > 1e-12 else 0.0
    return {'mean_live_norm': live, 'mean_frozen_norm': base,
            'ratio': ratio, 'min_ratio': float(min_ratio),
            'pass': bool(ratio >= float(min_ratio))}
