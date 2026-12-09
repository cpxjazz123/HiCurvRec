"""Standalone RecBole3.0-compatible RQ-VAE wrapper for HG-Rec."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

import json
from pathlib import Path

from losses import build_loss, reconstruction_loss

from .layers import MLP, RQLayer


def _tree_config() -> dict:
    path = Path(__file__).resolve().parents[1] / "config" / "train_config.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError:
        return {}


def _repo_root() -> Path | None:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "assets" / "behavior_graph_2018" / "undirected.npz").is_file():
            return parent
    return None


class RQVAE(nn.Module):
    """Encode semantic item embeddings into residual-quantized integer SIDs."""

    def __init__(self, config: Any, *, in_dim: int, distance=None):
        super().__init__()
        self.config = config
        self.in_dim = int(in_dim)
        self._num_items = 0
        hidden_sizes = tuple(int(size) for size in config.hidden_sizes)
        self.encoder_sizes = (int(in_dim), *hidden_sizes, int(config.codebook_dim))
        self.encoder = MLP(list(self.encoder_sizes), dropout=float(config.dropout))
        # The metric comes from the caller; the model does not choose one.
        self.rq = RQLayer(config, distance=distance)
        self.decoder = MLP(list(self.encoder_sizes[::-1]), dropout=float(config.dropout))
        # The framework's export gate always calls get_indices(raw embeddings).
        # GrIS must therefore reproduce its own APPNP input here; training still
        # feeds the precomputed fused features for speed.
        self._graph = False
        self._graph_autoload = bool(getattr(config, "autoload_graph", True))

    def _ensure_graph(self):
        if self._graph is not False:
            return self._graph
        if not self._graph_autoload or self.in_dim != 768:
            self._graph = None
            return None
        root = _repo_root()
        if root is None:
            self._graph = None
            return None
        import sys
        import torch
        import gris
        tree = Path(__file__).resolve().parents[1]
        if str(tree) not in sys.path:
            sys.path.insert(0, str(tree))
        graph = gris.load_behavior_graph(root)
        if graph["nodes"] != self._num_items:
            self._graph = None
            return None
        cfg = _tree_config()
        device = next(self.parameters()).device
        adjacency = gris.gcn_normalized_adjacency(
            torch.stack([graph["src"], graph["dst"]]), graph["weight"],
            self._num_items, device=device)
        self._graph = (adjacency, float(cfg.get("GRAPH_ALPHA", 0.1)),
                       int(cfg.get("GRAPH_STEPS", 10)),
                       bool(cfg.get("INPUT_STANDARDIZE", True)))
        return self._graph

    def _fuse(self, embeddings: torch.Tensor) -> torch.Tensor:
        graph = self._ensure_graph()
        if graph is None:
            return embeddings
        adjacency, alpha, steps, standardize = graph
        import gris
        with torch.no_grad():
            fused = gris.appnp_propagate(embeddings, adjacency, alpha, steps)
        if standardize:
            fused = (fused - fused.mean(dim=0)) / fused.std(dim=0, unbiased=False).clamp_min(1e-6)
        return fused

    def forward(self, embeddings: torch.Tensor, return_quantized: bool = False):
        """Return the reconstruction, the per-level loss parts, unused codes, tokens.

        The parts are `(commitment, codebook)` pairs, one per residual level; the
        model does not turn them into a scalar. That is `losses/quantization.py`.
        """
        encoded = self.encoder(embeddings)
        quantized, quant_parts, unused_codes, tokens = self.rq(encoded)
        reconstructed = self.decoder(quantized)
        if return_quantized:
            return reconstructed, quant_parts, int(unused_codes), tokens, quantized
        return reconstructed, quant_parts, int(unused_codes), tokens

    @torch.no_grad()
    def get_indices(self, embeddings: torch.Tensor, *, infer_use_sk: bool = False) -> torch.Tensor:
        self._num_items = int(embeddings.shape[0])
        embeddings = self._fuse(embeddings)
        encoded = self.encoder(embeddings)
        _, _, _, tokens = self.rq(encoded, infer_use_sk=infer_use_sk)
        return tokens

    @torch.no_grad()
    def init_codebook(self, embeddings: torch.Tensor) -> None:
        encoded = self.encoder(embeddings)
        self.rq.init_codebook(encoded, embeddings.device)

    @torch.no_grad()
    def refit_codebooks(self, embeddings: torch.Tensor, seed: int = 42) -> None:
        """Periodic residual KMeans refit; the RQ equations are unchanged."""
        from sklearn.cluster import KMeans
        import numpy as np
        encoded = self.encoder(embeddings)
        residual = encoded.detach().cpu().numpy()
        for level, layer in enumerate(self.rq.vq_layers):
            centers = KMeans(n_clusters=layer.n_embed, n_init=10,
                             random_state=seed + level).fit(residual).cluster_centers_
            layer.embed.weight.data.copy_(torch.from_numpy(centers).to(layer.embed.weight))
            codes = ((residual[:, None, :] - centers[None, :, :]) ** 2).sum(-1).argmin(1)
            residual = residual - centers[codes]

    def compute_loss(
        self,
        embeddings: torch.Tensor,
        reconstructed: torch.Tensor,
        quant,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Total and reconstruction loss, computed by the registry, not here.

        `quant` is what `forward` handed out: the per-level `(commitment, codebook)`
        parts. A caller outside the trainer that computed the scalar itself may still
        pass that scalar, which is added as before -- the framework's checkpoint probe
        does exactly that with a tree whose forward returns a loss.
        """
        if torch.is_tensor(quant):
            recon_only = reconstruction_loss(reconstructed, embeddings)
            return recon_only + quant, recon_only
        total, components = build_loss(self.config)(reconstructed, embeddings, quant)
        return total, components["reconstruction"]
