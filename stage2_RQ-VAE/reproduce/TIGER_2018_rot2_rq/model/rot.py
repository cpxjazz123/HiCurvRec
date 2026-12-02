"""Rotation Trick (Fifty et al., "Restructuring Vector Quantization with the
Rotation Trick", arXiv 2410.06424, Algorithm 1 and Appendix A.5).

Forward: q~ = q (the hard nearest code, unchanged).
Backward: the encoder receives grad_e = (||q||/||e||) R^T grad_q~ where
R is the rotation that aligns e with q, built with two Householder
reflections (Appendix A.5): a = (e+q)/||e+q||, b = (e-q)/||e-q||,
R = (I - 2 b b^T)(I - 2 a a^T).  The scaling and rotation are stop-gradient
constants; the codebook updates through the original VQ loss terms only.
"""

from __future__ import annotations

import torch


def rotation_matrix(e: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """The rotation of the plane span(e, q) that aligns e with q (paper App. A.5).

    Built explicitly in the (u, alpha) plane with u = e/||e|| and alpha the unit
    component of q orthogonal to u:
        R = cos*(u u^T + a a^T) + sin*(a u^T - u a^T) + (I - u u^T - a a^T),
    cos = u.q_hat, sin = ||q_hat - cos u||; it maps u to q_hat and preserves the
    orthogonal complement.  Degenerate pairs (zero vectors, collinear) get I.
    """
    identity = torch.eye(e.shape[-1], device=e.device).expand(e.shape[0], -1, -1)
    ne = e.norm(dim=-1, keepdim=True)
    nq = q.norm(dim=-1, keepdim=True)
    u = e / ne.clamp_min(eps)
    w = q / nq.clamp_min(eps)
    cos = (u * w).sum(-1, keepdim=True).clamp(-1.0, 1.0)
    orth = w - cos * u
    sin = orth.norm(dim=-1, keepdim=True)
    degenerate = (ne < eps) | (nq < eps) | (sin < eps)
    alpha = orth / sin.clamp_min(eps)
    uu = u.unsqueeze(-1) * u.unsqueeze(-2)
    aa = alpha.unsqueeze(-1) * alpha.unsqueeze(-2)
    au = alpha.unsqueeze(-1) * u.unsqueeze(-2)
    ua = u.unsqueeze(-1) * alpha.unsqueeze(-2)
    plane = uu + aa
    R = cos.unsqueeze(-1) * plane + sin.unsqueeze(-1) * (au - ua) + (identity - plane)
    return torch.where(degenerate.unsqueeze(-1), identity, R)


class RotationSTE(torch.autograd.Function):
    """q~ = q in the forward; the backward propagates (||q||/||e||) R^T grad to e."""

    @staticmethod
    def forward(ctx, e: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(e, q)
        return q

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        e, q = ctx.saved_tensors
        ne = e.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        nq = q.norm(dim=-1, keepdim=True)
        scale = (nq / ne).detach()
        R = rotation_matrix(e, q).detach()
        grad_e = scale * torch.bmm(grad.unsqueeze(1), R).squeeze(1)
        return grad_e, None
