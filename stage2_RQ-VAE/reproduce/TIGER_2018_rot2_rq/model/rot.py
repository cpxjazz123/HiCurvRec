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
        idx = u.detach().abs().argmin(-1, keepdim=True)
        v = torch.zeros_like(u).scatter_(-1, idx, 1.0)
        v = v - (v * u.detach()).sum(-1, keepdim=True) * u.detach()
        v = v / v.norm(dim=-1, keepdim=True).clamp_min(tiny)
        g_exact = (grad - 2 * (grad * u.detach()).sum(-1, keepdim=True) * u.detach()
                   - 2 * (grad * v).sum(-1, keepdim=True) * v)
        g = torch.where(exact, g_exact, g)
        if ctx.unit_scale:
            # The decoder sees the hard Q itself, so the norm ratio only
            # shrinks the encoder gradient; keep the rotation, drop the scale.
            return g.detach(), None, None
        return (scale * g).detach(), None, None


_CUMULATIVE_ROTATION = RotationSTE  # patchable seam for the cumulative (not per-level) rotation


class ChainThenRotation(torch.autograd.Function):
    """Reverse-order serial reconstruction: VJP = J_rotation^T (J_chain^T g).

    The decoder value is the hard cumulative Q.  The per-level residual chain is
    applied to the decoder gradient first (the chain sees the same gradient as
    the stable chain control), then the author's cumulative rotation and scale
    are applied to the result.  ``J_chain`` is obtained by differentiating the
    quantised tensor with respect to the encoder output inside this backward;
    the forward detaches Q so the decoder graph carries no other path to the
    encoder.
    """

    @staticmethod
    def forward(ctx, encoded: torch.Tensor, quantized: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(encoded, quantized)
        return quantized.detach()

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        encoded, quantized = ctx.saved_tensors
        g_chain = torch.autograd.grad(quantized, encoded, grad, retain_graph=True)[0]
        # A custom Function's backward runs under no_grad; the rotation VJP
        # needs a fresh differentiable graph.
        with torch.enable_grad():
            e = encoded.detach().requires_grad_(True)
            q = quantized.detach()
            g_rot = torch.autograd.grad(_CUMULATIVE_ROTATION.apply(e, q), e, g_chain)[0]
        return g_rot.detach(), None


class ChainThenRotationRadial(torch.autograd.Function):
    """Chain-then-rotation with the rotation's radial VJP kept outside the chain.

    The round-3 diagnosis found that the serial composition attenuates the
    component of the rotation VJP along the encoder vector by ~3.4x at epoch 15
    (1.33e-6 vs 2.09e-6) while the tangential component stays comparable; the
    encoder norm then shrinks and ``||Q||/||e||`` runs away.  This variant
    changes one connection only: split the rotation VJP into its radial and
    tangential parts, send the tangential part through the per-level chain and
    keep the radial part as the author's rotation produced it.
    """

    @staticmethod
    def forward(ctx, encoded: torch.Tensor, quantized: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(encoded, quantized)
        return quantized.detach()

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        encoded, quantized = ctx.saved_tensors
        with torch.enable_grad():
            e = encoded.detach().requires_grad_(True)
            q = quantized.detach()
            g_rot = torch.autograd.grad(_CUMULATIVE_ROTATION.apply(e, q), e, grad)[0]
            u = e / e.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            radial = (g_rot * u).sum(-1, keepdim=True) * u
            tangential = g_rot - radial
        g_chain = torch.autograd.grad(quantized, encoded, tangential, retain_graph=True)[0]
        return (g_chain + radial).detach(), None
