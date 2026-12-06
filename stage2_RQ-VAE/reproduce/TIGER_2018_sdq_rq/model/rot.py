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
    """q~ = q in the forward; the backward follows the author's VQ-VAE branch.

    Aligned with ``get_very_efficient_rotation`` and the ``rot`` branch of
    Fifty et al. (SHA 99104924): the half-angle vector w = (u + q_hat)/||.|| is
    stop-gradient, the normalised directions use the additive 1e-6 denominator,
    and the output scale ||q||/(||e|| + 1e-6) is stop-gradient.  The gradient to
    e is the scale times the rotation's transpose applied to the incoming
    gradient, with q detached.
    """

    @staticmethod
    def forward(ctx, e: torch.Tensor, q: torch.Tensor,
                unit_scale: bool = False) -> torch.Tensor:
        ctx.save_for_backward(e, q)
        ctx.unit_scale = unit_scale
        return q

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        e, q = ctx.saved_tensors
        eps = 1e-6
        ne = e.norm(dim=-1, keepdim=True)
        nq = q.norm(dim=-1, keepdim=True)
        u = e / (ne + eps)
        qn = q / (nq + eps)
        s = u + qn
        ns = s.norm(dim=-1, keepdim=True)
        # Normalise by the true norm; only an undefined (zero) sum falls back to
        # zero, which is finite and weakens no valid reflection (issue 628).
        tiny = torch.finfo(s.dtype).tiny
        w = torch.where(ns > 0, s / ns.clamp_min(tiny),
                        torch.zeros_like(s)).detach()
        scale = (nq / (ne + eps)).detach()
        g = grad - 2 * (grad * w).sum(-1, keepdim=True) * w
        # VJP of the forward's third term 2(e.u)qn is 2(g.qn)u (u, qn stop-grad).
        g = g + 2 * (grad * qn.detach()).sum(-1, keepdim=True) * u.detach()
        # Exact antipodal pair (the half-angle sum is exactly zero): the author's
        # w is undefined and the rank-one limit loses the 180-degree plane
        # rotation (issue 630).  Rotate that plane by 180 degrees with a
        # deterministic orthogonal direction v and keep the orthogonal complement.
        exact = (ns <= tiny) & (ne > eps)
        # The fallback needs a true unit encoder direction: the soft-normalised
        # u = e/(||e||+1e-6) has norm < 1, so u u^T is not an orthogonal
        # projection.  Use e/||e|| only inside this singular branch (issue 655);
        # the normal branch keeps the author's additive denominator above.
        u_true = (e.detach() / ne.clamp_min(tiny)).detach()
        idx = u_true.abs().argmin(-1, keepdim=True)
        v = torch.zeros_like(u_true).scatter_(-1, idx, 1.0)
        v = v - (v * u_true).sum(-1, keepdim=True) * u_true
        v = v / v.norm(dim=-1, keepdim=True).clamp_min(tiny)
        g_exact = (grad - 2 * (grad * u_true).sum(-1, keepdim=True) * u_true
                   - 2 * (grad * v).sum(-1, keepdim=True) * v)
        g = torch.where(exact, g_exact, g)
        if ctx.unit_scale:
            # The decoder sees the hard Q itself, so the norm ratio only
            # shrinks the encoder gradient; keep the rotation, drop the scale.
            return g.detach(), None, None
        return (scale * g).detach(), None, None
