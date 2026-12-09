"""CARD NU-RQ-VAE: learnable invertible non-uniform transform (arXiv:2604.26427v1).

Ported from the author code ``reprodce_data/code/CARD/nu-rq-vae/models/nu_rqvae.py``
(``_kuma_h`` / ``_kuma_h_inv``). The transform maps the encoder latent ``h`` to an
approximately uniform space, residual quantisation happens there, and the decoder
receives ``T^{-1}(d_hat)``. The RQ core (hard nearest, residual chain, STE,
commitment/codebook, 3x256x32, KMeans init, SID export) is untouched.

Paper equations: ``md/26_CARD.md`` Eq. (kumaraswamy_cdf/logistic), ``L_NUQ``, and
``L_overall = L_Sem + lambda_NUQ L_NUQ``. Only the Kumaraswamy variant is ported
(the author's default); the visual semantic unit is out of scope and recorded as
information loss in the alignment evidence.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn import functional as F

EPS = 1e-6


class NonUniformTransform(nn.Module):
    """Per-dimension Kumaraswamy CDF on sigmoid(h) with learnable a, b."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.a_raw = nn.Parameter(torch.zeros(int(dim)))
        self.b_raw = nn.Parameter(torch.zeros(int(dim)))
        # The paper normalises x before the CDF. The frozen encoder's scale is
        # far below the author's, so the affine is learnable, initialised from
        # the full training corpus once before codebook init. It stays invertible
        # with the Kumaraswamy pair and is stored in the checkpoint.
        self.shift = nn.Parameter(torch.zeros(int(dim)))
        self.log_scale = nn.Parameter(torch.zeros(int(dim)))


    @torch.no_grad()
    def set_input_scale(self, latent: torch.Tensor) -> None:
        self.shift.copy_(latent.mean(dim=0))
        self.log_scale.copy_(-latent.std(dim=0, unbiased=False).clamp_min(1e-6).log())

    def kuma_params(self) -> tuple[torch.Tensor, torch.Tensor]:
        return F.softplus(self.a_raw) + EPS, F.softplus(self.b_raw) + EPS

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z = (z - self.shift) * torch.exp(self.log_scale)
        x = torch.sigmoid(z).clamp(EPS, 1.0 - EPS)
        a, b = self.kuma_params()
        inner = (1.0 - x.pow(a)).clamp(EPS, 1.0)
        y = 1.0 - inner.pow(b)
        return y.clamp(EPS, 1.0 - EPS)

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        y = y.clamp(EPS, 1.0 - EPS)
        a, b = self.kuma_params()
        one_minus_y = (1.0 - y).clamp(EPS, 1.0)
        inner = 1.0 - one_minus_y.pow(1.0 / b)
        inner = inner.clamp(EPS, 1.0 - EPS)
        x = inner.pow(1.0 / a)
        x = x.clamp(EPS, 1.0 - EPS)
        return torch.log(x / (1.0 - x)) * torch.exp(-self.log_scale) + self.shift
