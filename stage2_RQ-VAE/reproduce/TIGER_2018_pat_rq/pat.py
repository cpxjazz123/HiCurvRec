"""PAT: popularity-weighted token-entropy regularizer (arXiv:2612.08742v1).

Tokenizer-training-only term. The RQ-VAE forward, hard nearest assignment,
residual chain, STE and SID export are untouched; this module only reads the
current batch's hard codes and per-level residuals and returns Eq.
``eq:pat-item-loss`` times ``lambda`` for the trainer to add.

Paper facts (``reprodce_data/md/25_PAT.md`` / ``content/method.tex``):

* ``E_{l,k}`` starts at ``1/M`` and is updated per mini-batch with
  ``rho_t = 2^{-|B_t|/H}``, ``H = |I|`` (item corpus size); the readout is
  L1-normalised.
* ``q_{i,l,k} = softmax_{k in N_{i,l}}(-d_{i,l,k}/(s_l*tau))`` over the
  ``K_c`` nearest codes.
* ``b_{l,k} = log(sg(E_{l,k}) / (1/M))``; the loss is
  ``(1/(L|B|)) sum_l sum_i pop_i sum_k q_{i,l,k} b_{l,k}``.

The paper does not disclose the numeric ``K_c``, ``tau``, ``lambda`` or the
``s_l`` normaliser (only search grids for lambda/tau); ``s_l`` here is the
batch mean of each item's nearest squared distance at that level, so the
softmax argument is dimensionless. These choices are registered in the
alignment evidence as adaptation assumptions.
"""
from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn


class PATRegularizer(nn.Module):
    """Per-level EMA popularity tracker plus the differentiable surrogate."""

    def __init__(self, codebook_num: int, codebook_size, *, lam: float,
                 tau: float, k_c: int, corpus_items: int) -> None:
        super().__init__()
        if codebook_num < 1:
            raise ValueError("codebook_num must be positive")
        sizes = ([int(codebook_size)] * codebook_num
                 if isinstance(codebook_size, int) else [int(s) for s in codebook_size])
        if len(sizes) != codebook_num:
            raise ValueError("codebook_size must have one entry per level")
        for size in sizes:
            if not 1 <= int(k_c) <= size:
                raise ValueError(f"k_c={k_c} must be in [1, {size}]")
        if not tau > 0:
            raise ValueError("PAT tau must be > 0")
        if lam < 0:
            raise ValueError("PAT lambda must be >= 0")
        if corpus_items < 1:
            raise ValueError("corpus_items must be positive")
        self.lam = float(lam)
        self.tau = float(tau)
        self.k_c = int(k_c)
        self.corpus_items = int(corpus_items)
        self.codebook_sizes = tuple(sizes)
        self.register_buffer(
            "ema",
            torch.stack([torch.full((size,), 1.0 / size) for size in sizes]),
        )
        self.last_readout: dict | None = None

    @torch.no_grad()
    def readout(self) -> torch.Tensor:
        """L1-normalised E_l (paper: sum_k E_{l,k} = 1)."""
        return self.ema / self.ema.sum(dim=1, keepdim=True)

    def soft_assignment(self, distances: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Top-K_c softmax over squared distances; tau -> 0 is the hard code."""
        k = min(self.k_c, distances.shape[1])
        top_d, top_i = torch.topk(distances, k, dim=1, largest=False)
        # s_l: the level's mean squared distance in this batch (detached). The
        # paper only says "s_l normalizes distances at level l"; using the full
        # distance matrix instead of the nearest shell avoids a small-scale
        # feedback loop that made the softmax gradients grow as codes died.
        scale = distances.mean().detach().clamp_min(1e-12)
        q = torch.softmax(-top_d / (scale * self.tau), dim=1)
        return q, top_i

    def forward(self, encoded: torch.Tensor, codes: torch.Tensor,
                pop_weights: torch.Tensor, layers
                ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Return ``lambda * L_hat_pop``, the unweighted ``L_hat_pop`` and stats.

        ``encoded`` is the encoder latent (with graph), ``codes`` the hard
        per-level codes from the same forward, ``pop_weights`` the mean-
        normalised item popularity of the batch rows and ``layers`` the RQ
        codebook layers.
        """
        if encoded.shape[0] != codes.shape[0] or encoded.shape[0] != pop_weights.shape[0]:
            raise ValueError("encoded, codes and pop_weights must share batch size")
        if codes.shape[1] != len(layers):
            raise ValueError("codes must carry one level per RQ layer")
        batch = int(encoded.shape[0])
        world = dist.get_world_size() if dist.is_initialized() else 1
        global_batch = max(1, batch * world)
        residual = encoded
        loss = encoded.new_zeros(())
        level_stats = []
        for level, layer in enumerate(layers):
            distances = layer._distances(residual)
            q, top_i = self.soft_assignment(distances)
            e = self.readout()[level].detach()
            b = torch.log(e / (1.0 / self.codebook_sizes[level]))
            loss = loss + (pop_weights.unsqueeze(1) * q * b[top_i]).sum() / batch

            mass = torch.zeros(self.codebook_sizes[level], dtype=torch.float32,
                               device=encoded.device)
            mass.scatter_add_(0, codes[:, level],
                              pop_weights.to(mass.dtype))
            batch_t = torch.tensor(float(batch), dtype=torch.float32,
                                   device=encoded.device)
            if world > 1:
                dist.all_reduce(mass, op=dist.ReduceOp.SUM)
                dist.all_reduce(batch_t, op=dist.ReduceOp.SUM)
            rho = 2.0 ** (-float(batch_t.item()) / float(self.corpus_items))
            estimate = mass / float(batch_t.item())
            self.ema[level].mul_(rho).add_(estimate, alpha=1.0 - rho)
            level_stats.append({
                "level": level,
                "rho": rho,
                "candidate_fraction": float(q.shape[1]) / float(layer.n_embed),
                "ema_max_share": float(self.readout()[level].max()),
                "q_entropy": float(-(q.detach() * q.detach().clamp_min(1e-12).log()).sum(1).mean()),
            })
            residual = residual - layer.embed_code(codes[:, level]).detach()
        loss = loss / len(layers)
        self.last_readout = {"levels": level_stats, "global_batch": global_batch,
                             "rho": 2.0 ** (-global_batch / self.corpus_items)}
        return self.lam * loss, loss, self.last_readout
