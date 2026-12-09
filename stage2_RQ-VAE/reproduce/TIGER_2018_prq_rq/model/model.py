"""Framework-compatible wrapper for the PRQ-KMeans tokenizer."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

import prq


class RQVAE(nn.Module):
    def __init__(self, config=None, *, in_dim: int = 768, **kwargs):
        super().__init__()
        self.config = config
        self.in_dim = int(in_dim)
        levels = int(config.codebook_num)
        size = int(config.codebook_size[0] if isinstance(config.codebook_size, (list, tuple))
                   else config.codebook_size)
        self.register_buffer("pca_mean", torch.zeros(self.in_dim))
        self.register_buffer("pca_components", torch.zeros(int(config.codebook_dim), self.in_dim))
        self.register_buffer("mu", torch.zeros(int(config.codebook_dim)))
        self.register_buffer("codebooks", torch.zeros(levels, size, int(config.codebook_dim)))

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        for key in ("pca_mean", "pca_components", "mu", "codebooks"):
            getattr(self, key).copy_(state_dict[key].to(getattr(self, key)))
        return torch.nn.modules.module._IncompatibleKeys([], [])

    def state_dict(self, *args, **kwargs):
        return {key: getattr(self, key).detach().clone()
                for key in ("pca_mean", "pca_components", "mu", "codebooks")}

    @torch.no_grad()
    def get_indices(self, embeddings, *, infer_use_sk: bool = False, item_ids=None):
        x = np.asarray(embeddings.cpu(), dtype=np.float64)
        if x.shape[1] == self.in_dim and self.pca_components.abs().sum() > 0:
            x = (x - self.pca_mean.cpu().numpy()) @ self.pca_components.cpu().numpy().T
        state = {"mu": self.mu.cpu().numpy(),
                 "codebooks": [c.cpu().numpy() for c in self.codebooks]}
        tokens, _, _ = prq.encode_prq(x, state)
        if item_ids is not None:
            tokens = tokens[np.asarray(item_ids.cpu() if hasattr(item_ids, "cpu") else item_ids)]
        return torch.as_tensor(tokens, dtype=torch.long)
