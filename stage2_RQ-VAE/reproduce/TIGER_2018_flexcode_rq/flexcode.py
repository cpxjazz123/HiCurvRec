"""FlexCode: dual-codebook tokenizer with popularity-aware token allocation.

Paper: arXiv:2511.20673v1 (``reprodce_data/md/30_FlexCode.md``), Issue #980.

Mechanism implemented here (no autoregressive branch; Stage3 owns ARG):

* semantic branch: RQ-VAE over frozen Sentence-T5 embeddings;
* collaborative branch: RQ-VAE over the frozen 32-d SASRec item embeddings
  (``reprodce_data/code/LETTER/RQ-VAE/ckpt/Instruments-32d-sasrec.pt``);
* budget gate ``g(i) = sigmoid(w * log1p(pop(i)) + b)`` and hard split
  ``L_CF = floor(g * L_total)``, ``L_SEM = L_total - L_CF``;
* shalow MLP router over ``log1p(pop)`` with temperature softmax; col ratio
  ``alpha``; sigmoid masks with ``tau_m=0.1``;
* CCA InfoNCE on the *decoded* reconstructions through projection heads;
* stratified load balancing and adjacent-popularity smoothness regularizers.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.layers import MLP, RQLayer


class _Branch(nn.Module):
    def __init__(self, in_dim: int, config: Any) -> None:
        super().__init__()
        hidden = tuple(int(value) for value in config.hidden_sizes)
        sizes = (int(in_dim), *hidden, int(config.codebook_dim))
        self.encoder = MLP(list(sizes), dropout=float(config.dropout))
        # Per-batch standardisation: Sentence-T5 item vectors are highly
        # anisotropic (across-item variance ~2.6e-7 at init); without it the
        # codebooks degenerate after one Adam step. This is an adaptation.
        self.norm = nn.BatchNorm1d(int(config.codebook_dim), track_running_stats=False)
        self.rq = RQLayer(config)
        self.decoder = MLP(list(sizes[::-1]), dropout=float(config.dropout))

    def encode(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.norm(self.encoder(inputs))

    def forward(self, inputs: torch.Tensor):
        encoded = self.encode(inputs)
        quantized, quant_loss, unused, tokens = self.rq(encoded)
        reconstructed = self.decoder(quantized)
        return encoded, quantized, quant_loss, unused, tokens, reconstructed


def _projection(dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(dim, 64), nn.ReLU(), nn.Linear(64, 32))


def _info_nce(left: torch.Tensor, right: torch.Tensor, tau: float) -> torch.Tensor:
    left = F.normalize(left, dim=-1)
    right = F.normalize(right, dim=-1)
    logits = left @ right.t() / float(tau)
    labels = torch.arange(left.shape[0], device=left.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


class FlexCode(nn.Module):
    """Dual RQ-VAE plus PATA router; framework-compatible ``get_indices``."""

    def __init__(self, config: Any, *, in_dim: int, col_dim: int = 32) -> None:
        super().__init__()
        self.config = config
        self.in_dim = int(in_dim)
        self.col_dim = int(col_dim)
        self.semantic = _Branch(in_dim, config)
        self.collaborative = _Branch(col_dim, config)
        self.router = nn.Sequential(nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, 2))
        self.gate_w = nn.Parameter(torch.tensor(float(getattr(config, "gate_init_w", 0.5))))
        self.gate_b = nn.Parameter(torch.tensor(float(getattr(config, "gate_init_b", -1.5))))
        self.cca_sem = _projection(int(in_dim))
        self.cca_col = _projection(int(col_dim))

    # -- router ---------------------------------------------------------
    def budget(self, pop: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logpop = torch.log1p(pop.clamp_min(0.0))
        alpha = torch.softmax(self.router(logpop.unsqueeze(-1)), dim=-1)[:, 0]
        g = torch.sigmoid(self.gate_w * logpop + self.gate_b)
        return g, alpha

    @staticmethod
    def masks(alpha: torch.Tensor, total: int, tau_m: float):
        k = torch.arange(1, total + 1, device=alpha.device, dtype=alpha.dtype)
        l_col = alpha * total
        l_sem = (1.0 - alpha) * total
        m_col = torch.sigmoid((l_col[:, None] - (k[None, :] - 0.5)) / float(tau_m))
        m_sem = torch.sigmoid((l_sem[:, None] - (k[None, :] - 0.5)) / float(tau_m))
        p_col = m_col / (m_col + m_sem + 1e-8)
        return m_col, m_sem, p_col

    def hard_split(self, g: torch.Tensor, total: int) -> torch.Tensor:
        return torch.floor(g * total).clamp(0, total).to(torch.long)

    # -- losses ---------------------------------------------------------
    def objective(self, sem: torch.Tensor, col: torch.Tensor, pop: torch.Tensor):
        total = int(self.config.total_tokens)
        _, _, q_sem, _, tok_sem, rec_sem = self.semantic(sem)
        _, _, q_col, _, tok_col, rec_col = self.collaborative(col)
        recon_sem = F.mse_loss(rec_sem, sem)
        recon_col = F.mse_loss(rec_col, col)
        quant = q_sem + q_col
        cca = _info_nce(self.cca_sem(rec_sem), self.cca_col(rec_col), float(self.config.tau))
        g, alpha = self.budget(pop)
        m_col, m_sem, p_col = self.masks(alpha, total, float(self.config.tau_m))
        # Stratified load balancing over popularity quartiles.
        order = torch.argsort(pop)
        bands = torch.chunk(order, 4)
        band_means = torch.stack([alpha[band].mean() for band in bands])
        lb = ((band_means - 0.5) ** 2).mean()
        # Local smoothness along the popularity order.
        smooth = (alpha[order][1:] - alpha[order][:-1]).pow(2).mean()
        terms = {
            "reconstruction": recon_sem + recon_col,
            "reconstruction_sem": recon_sem,
            "reconstruction_col": recon_col,
            "quantization": quant,
            "cca": cca,
            "lb": lb,
            "smooth": smooth,
        }
        loss = (recon_sem + recon_col + quant
                + float(self.config.lambda_cca) * cca
                + float(self.config.lambda_lb) * lb
                + float(self.config.lambda_smooth) * smooth)
        return loss, terms, (tok_sem, tok_col), (g, alpha, m_col, m_sem, p_col)

    # -- export ---------------------------------------------------------
    @torch.no_grad()
    def get_indices(self, sem: torch.Tensor, col: torch.Tensor | None = None,
                    pop: torch.Tensor | None = None, *, item_ids=None) -> torch.Tensor:
        if col is None or pop is None:
            raise ValueError("FlexCode export needs semantic, collaborative and popularity tensors")
        total = int(self.config.total_tokens)
        tok_sem = self.semantic.rq(self.semantic.encode(sem))[3]
        tok_col = self.collaborative.rq(self.collaborative.encode(col))[3]
        g, _ = self.budget(pop)
        split = self.hard_split(g, total)
        out = torch.empty((sem.shape[0], total), dtype=torch.long, device=sem.device)
        for item in range(sem.shape[0]):
            n_col = int(split[item])
            out[item, :n_col] = tok_col[item, :n_col]
            out[item, n_col:] = tok_sem[item, :total - n_col]
        if item_ids is not None:
            out = out[torch.as_tensor(item_ids, device=out.device, dtype=torch.long)]
        return out

    def semantic_aliases(self) -> dict[str, torch.Tensor]:
        """Read-only checkpoint view for sid_quality (semantic branch)."""
        aliases: dict[str, torch.Tensor] = {}
        for name, value in self.semantic.encoder.mlp.named_parameters():
            part = name.split("mlp.", 1)[-1]
            aliases["encoder.mlp." + part] = value.detach().clone()
        for level, vq in enumerate(self.semantic.rq.vq_layers):
            weight = vq.get_code_embs().detach().clone()
            aliases[f"rq.vq_layers.{level}.embed.weight"] = weight
            aliases[f"rq.levels.{level}.embed.weight"] = weight
        return aliases
