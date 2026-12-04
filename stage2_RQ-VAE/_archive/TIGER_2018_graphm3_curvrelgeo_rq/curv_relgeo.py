"""Scale-invariant product-curvature relational geodesic alignment (issue #599)."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
import curvdiff_m3 as CD

CMAX = 0.8
BLOCKS = 4
BLOCK_DIM = 8
MAX_PAIRS = 256

def raw_to_curvature(raw_c: torch.Tensor) -> torch.Tensor:
    return CMAX * torch.tanh(raw_c)

def init_raw(curvatures) -> torch.Tensor:
    c = torch.as_tensor(curvatures, dtype=torch.float32)
    return torch.atanh(torch.clamp(c / CMAX, -0.99, 0.99))

def latent_block_rms(values: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
    if valid is not None:
        values = values[valid]
    if values.shape[0] == 0:
        return torch.zeros(BLOCKS, device=values.device)
    blocks = values.reshape(values.shape[0], BLOCKS, BLOCK_DIM)
    return torch.sqrt(blocks.square().mean(dim=(0, 2)) + 1e-8)

def pairwise_distance(values: torch.Tensor, curvatures: torch.Tensor, scales: torch.Tensor | None = None) -> torch.Tensor:
    """Vectorised M x M product-manifold geodesic distances."""
    if values.ndim != 2 or values.shape[1] != BLOCKS * BLOCK_DIM:
        raise ValueError("values must be [M, 32]")
    if scales is None:
        scales = torch.ones(BLOCKS, dtype=values.dtype, device=values.device)
    m = values.shape[0]
    left = values[:, None, :].expand(m, m, values.shape[1]).reshape(-1, values.shape[1])
    right = values[None, :, :].expand(m, m, values.shape[1]).reshape(-1, values.shape[1])
    d = CD.manifold_distance(left, right, curvatures, scales).reshape(m, m)
    d = 0.5 * (d + d.T)
    d.diagonal().zero_()
    return d

class CurvRelGeoModule(nn.Module):
    def __init__(self, curvatures, teacher_coords, teacher_valid, teacher_scales):
        super().__init__()
        self.raw_c = nn.Parameter(init_raw(curvatures))
        self.register_buffer("teacher_coords", torch.as_tensor(teacher_coords, dtype=torch.float32))
        self.register_buffer("teacher_valid", torch.as_tensor(teacher_valid, dtype=torch.bool))
        self.register_buffer("teacher_scales", torch.as_tensor(teacher_scales, dtype=torch.float32))
        self.register_buffer("teacher_curvatures", torch.as_tensor(curvatures, dtype=torch.float32))
        self.kappa = float(torch.as_tensor(curvatures).abs().max().clamp(max=1.0))
        self.last_stats = {}

    def student_distance(self, values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        chosen = values[valid][:MAX_PAIRS]
        sigma = latent_block_rms(chosen).detach().clamp_min(1e-2)
        if chosen.shape[0] < 2:
            return torch.zeros(0, 0, device=values.device)
        normalized = chosen.reshape(chosen.shape[0], BLOCKS, BLOCK_DIM) / sigma.reshape(1, BLOCKS, 1)
        return pairwise_distance(normalized.reshape(chosen.shape[0], -1), raw_to_curvature(self.raw_c))

    def teacher_distance(self, indices: torch.Tensor) -> torch.Tensor:
        chosen = self.teacher_coords[indices][:MAX_PAIRS]
        return pairwise_distance(chosen, self.teacher_curvatures, self.teacher_scales)

    def forward(self, quantized: torch.Tensor, target_indices: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        if int(valid.sum()) < 2:
            self.last_stats = {"relgeo_kl": 0.0, "latent_block_rms": [0.0] * BLOCKS}
            return quantized.sum() * 0.0
        idx = torch.where(valid)[0][:MAX_PAIRS]
        student = self.student_distance(quantized, valid)
        teacher = self.teacher_distance(target_indices[idx])
        if student.numel() == 0:
            return quantized.sum() * 0.0
        off = ~torch.eye(student.shape[0], dtype=torch.bool, device=student.device)
        s_man = torch.quantile(teacher[off], 0.25).clamp_min(1e-6)
        s_stu = torch.quantile(student[off].detach(), 0.25).clamp_min(1e-6)
        mask = off.to(teacher.dtype)
        logits_p = (-teacher.square() / (2.0 * s_man * s_man)).masked_fill(~off, -1e30)
        logits_q = (-student.square() / (2.0 * s_stu * s_stu)).masked_fill(~off, -1e30)
        logp = F.log_softmax(logits_p, dim=1)
        logq = F.log_softmax(logits_q, dim=1)
        p = logp.exp() * mask
        kl = (p * (logp - logq) * mask).sum(1).mean()
        rms = latent_block_rms(quantized[valid])
        self.last_stats = {"relgeo_kl": float(kl.detach()), "latent_block_rms": [float(x) for x in rms.detach()]}
        return 0.5 * self.kappa * kl
