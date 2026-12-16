"""Issue #1161: frozen L1/L2 prefixes and L3-residual-only training.

L1 and L2 tokens/quantized vectors always come from the frozen Phase-1 model.
The trainable model owns the encoder, the L3 codebook, and the decoder; its
residual is computed against the frozen cumulative prefix.  No gradient can
reach either frozen codebook or either frozen assignment.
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


def _load_state(config, in_dim: int, device: torch.device) -> RQVAE:
    if sha256(PHASE1_CKPT) != PHASE1_SHA256:
        raise ValueError('Phase-1 checkpoint sha256 mismatch')
    payload = torch.load(PHASE1_CKPT, map_location='cpu', weights_only=False)
    model = RQVAE(config, in_dim=int(in_dim))
    missing, unexpected = model.load_state_dict(payload['state_dict'], strict=False)
    if missing or unexpected:
        raise ValueError(f'Phase-1 state mismatch: missing={missing} unexpected={unexpected}')
    model.to(device)
    return model


def load_phase1(config, in_dim: int, device: torch.device) -> RQVAE:
    """Fully frozen Phase-1 encoder and all three frozen levels."""
    model = _load_state(config, in_dim, device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    # L1/L2 inference on every rank; skip DDP code-count reductions.
    for layer in model.rq.vq_layers[:2]:
        layer._skip_ddp_reduce = True
    return model


def load_trainable(config, in_dim: int, device: torch.device) -> RQVAE:
    """Trainable encoder/decoder/L3; L1 and L2 parameters frozen."""
    model = _load_state(config, in_dim, device)
    for layer in model.rq.vq_layers[:2]:
        for parameter in layer.parameters():
            parameter.requires_grad_(False)
    return model


def frozen_prefix(phase1: RQVAE, embeddings: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Frozen cumulative L1+L2 vector and both token columns."""
    with torch.no_grad():
        z0 = phase1.encoder(embeddings)
        q1, _, _, t1 = phase1.rq.vq_layers[0](z0, infer_use_sk=False)
        q2, _, _, t2 = phase1.rq.vq_layers[1](z0 - q1)
    return (q1 + q2).detach(), t1.detach(), t2.detach()


def forward_v63(trainable: RQVAE, phase1: RQVAE, embeddings: torch.Tensor) -> dict:
    """z -> frozen q1,q2 -> trainable L3 residual -> decode(q1+q2+q3)."""
    z = trainable.encoder(embeddings)
    q12, t1, t2 = frozen_prefix(phase1, embeddings)
    q3, l3, _, t3 = trainable.rq.vq_layers[2](z - q12)
    quantized = q12 + q3
    reconstructed = trainable.decoder(quantized)
    return {
        'reconstructed': reconstructed,
        'quant_loss': l3,
        'q12': q12,
        'q3': q3,
        'quantized': quantized,
        'l1_tokens': t1,
        'l2_tokens': t2,
        'l3_tokens': t3,
        'tokens': torch.cat([t1.view(-1, 1), t2.view(-1, 1), t3.view(-1, 1)], dim=1),
    }


@torch.no_grad()
def encode_tokens(trainable: RQVAE, phase1: RQVAE, embeddings: torch.Tensor) -> torch.Tensor:
    out = forward_v63(trainable, phase1, embeddings)
    return out['tokens'].detach()


def build_head(input_dim: int = 32) -> nn.Linear:
    head = nn.Linear(int(input_dim), 32, bias=True)
    nn.init.xavier_normal_(head.weight)
    nn.init.zeros_(head.bias)
    return head


def l3_features(out: dict) -> torch.Tensor:
    """The only feature fed to the L3 target head."""
    return out['q3']


def assert_double_freeze(sid, phase1_sid):
    """Hard export assertion: columns 1 and 2 equal Phase 1 exactly."""
    import numpy as np
    sid = np.asarray(sid, dtype=np.int64)
    ref = np.asarray(phase1_sid, dtype=np.int64)
    if sid.ndim != 2 or ref.ndim != 2 or sid.shape[0] != ref.shape[0] or sid.shape[1] < 2:
        raise ValueError("SID shape mismatch")
    n1 = int((sid[:, 0] != ref[:, 0]).sum())
    n2 = int((sid[:, 1] != ref[:, 1]).sum())
    if n1 or n2:
        raise RuntimeError(f"L1/L2 prefix freeze failed: col1={n1} col2={n2}")
    return {"items": int(sid.shape[0]), "col1_mismatches": 0, "col2_mismatches": 0}

# v63 public name
forward_v63 = forward_v63
