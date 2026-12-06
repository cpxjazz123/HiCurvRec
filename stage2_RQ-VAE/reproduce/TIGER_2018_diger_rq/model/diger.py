"""DIGER residual quantizer: learned-sigma Gumbel selection + soft codebook update.

The author's ``VectorQuantizer.forward`` path for ``l2`` with
``use_learnable_sigma_gumbel=True`` and ``use_indicator_ste=True`` is:

    logits = -distance
    ret, sigma = AutoSigmaGumbel(logits, tau=2.0, hard=True)
    indices = argmax(ret)                    # the sampled hard code
    Ind = one_hot(indices) - ret.detach() + ret
    x_q = Ind @ codebook                     # hard forward, soft VJP

The VQ loss uses that same ``x_q`` -- the codebook term keeps the soft gradient
to the entries, the commitment term reaches the encoder -- exactly as the
author computes it at ``vq.py:1209-1212``.  The residual recursion uses ``x_q``.
Inference / SID export is the deterministic ``argmax(logits)`` path.
"""

from __future__ import annotations

import torch
import torch.distributed as distributed
import torch.nn.functional as F

from losses.codebook import codebook_loss
from losses.commitment import commitment_loss

from .auto_sigma import AutoSigmaGumbel
from .layers import VQLayer

#: The author's inference temperature (paper: tau=2.0).
DIGER_TAU = 2.0


class DigerVQLayer(VQLayer):
    """One residual level with the author's AutoSigmaGumbel selector."""

    def __init__(self, codebook_size, codebook_dim, beta=0.25, sk_epsilon=-1.0,
                 sk_iters=-1, distance=None):
        super().__init__(codebook_size, codebook_dim, beta, sk_epsilon, sk_iters,
                         distance=distance)
        # The author default is initial_sigma=1.0; the issue fixes tau=2.0.
        self.auto_sigma_module = AutoSigmaGumbel({"initial_sigma": 1.0})
        self.tau = DIGER_TAU
        object.__setattr__(self, "_last_sigma", None)

    def mean_sigma(self) -> torch.Tensor:
        if self._last_sigma is None:
            raise RuntimeError("the DIGER quantizer has not run a forward pass yet")
        return self._last_sigma

    def forward(self, x: torch.Tensor, infer_use_sk: bool = False):
        # Sinkhorn is not part of DIGER's assignment: the author's learned-sigma
        # path selects through the Gumbel softmax / deterministic argmax below.
        del infer_use_sk
        latent = x.view(-1, self.dim)
        logits = -self._distances(latent)
        codebook = self.get_code_embs()
        if logits.dtype != codebook.dtype:
            logits = logits.float()

        ret, sigma = self.auto_sigma_module(logits, tau=self.tau, hard=True, dim=-1)
        indices = ret.argmax(dim=-1)
        onehot = F.one_hot(indices, self.n_embed)
        used = onehot.sum(0)
        if distributed.is_initialized() and not getattr(self, "_skip_ddp_reduce", False):
            distributed.all_reduce(used, op=distributed.ReduceOp.SUM)
        unused_codes = int((used == 0).sum().item())

        ind_hard = onehot.to(ret.dtype)
        ind = ind_hard - ret.detach() + ret
        x_q = (ind @ codebook).view(x.shape)
        # The author scores the STE output: the codebook term keeps the soft
        # gradient into the entries, the commitment term into the encoder.
        quant_parts = (commitment_loss(latent, x_q), codebook_loss(latent, x_q))
        object.__setattr__(self, "_last_sigma", sigma)
        return x_q, quant_parts, unused_codes, indices.view(*x.shape[:-1])
