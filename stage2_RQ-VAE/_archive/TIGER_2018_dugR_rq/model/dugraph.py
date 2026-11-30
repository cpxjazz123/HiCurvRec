"""Issue #347: the dual-graph GGNN fusion before the residual quantiser.

The item's fixed T5 vector enters two 2-layer GGNNs: the branch O over the original weighted
behaviour graph, the branch A over the augmented graph (the original edges + the triangle
supernodes, giving item->supernode->item propagation).  The concatenated states are projected to the
original dimension and added as a residual to the item vector; the RQ-VAE then sees the fused input.
The supernodes are propagation-only (no SID); the native loss/codebook/export are untouched.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HIDDEN = 128
DATA_FILE = ("results", "research", "issue347", "graph_347.npz")


def repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "stage1_GeneEmbedding").is_dir() and (parent / "stage2_RQ-VAE").is_dir():
            return parent
    raise RuntimeError("repository root not found above " + __file__)


class GGNNLayer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.wz = nn.Linear(2 * dim, dim)
        self.wr = nn.Linear(2 * dim, dim)
        self.wh = nn.Linear(2 * dim, dim)

    def forward(self, h: torch.Tensor, agg: torch.Tensor) -> torch.Tensor:
        cat = torch.cat([h, agg], dim=-1)
        z = torch.sigmoid(self.wz(cat))
        r = torch.sigmoid(self.wr(cat))
        hh = torch.tanh(self.wh(torch.cat([r * h, agg], dim=-1)))
        return (1.0 - z) * h + z * hh


class DualGraphFusion(nn.Module):
    def __init__(self, in_dim: int, hidden: int = HIDDEN):
        super().__init__()
        path = repo_root().joinpath(*DATA_FILE)
        data = np.load(path)
        n = int(data["adj_indptr"].shape[0] - 1)
        dim = int(in_dim)
        # the original graph, row-normalised (the weighted mean aggregate)
        indptr = data["adj_indptr"]; indices = data["adj_indices"]; vals = data["adj_data"]
        rows = np.repeat(np.arange(n), np.diff(indptr))
        deg = np.maximum(np.diff(indptr), 1).astype(np.float32)
        norm = (vals.astype(np.float32) / deg[rows]).astype(np.float32)
        adj = torch.sparse_csr_tensor(torch.from_numpy(indptr), torch.from_numpy(indices),
                                      torch.from_numpy(norm), size=(n, n))
        self.register_buffer("adj_pp", torch.from_numpy(indptr))
        self.register_buffer("adj_ii", torch.from_numpy(indices))
        self.register_buffer("adj_vv", torch.from_numpy(norm))
        # the triangle supernode incidence: item -> supernode (3 members each)
        iptr = data["inc_indptr"]; iidx = data["inc_indices"]
        irows = np.repeat(np.arange(n), np.diff(iptr))
        ideg = np.maximum(np.diff(iptr), 1).astype(np.float32)
        inc = torch.sparse_csr_tensor(torch.from_numpy(iptr), torch.from_numpy(iidx),
                                      torch.from_numpy((1.0 / ideg[irows]).astype(np.float32)),
                                      size=(n, int(data["triangles"].shape[0])))
        self.register_buffer("inc_pp", torch.from_numpy(iptr))
        self.register_buffer("inc_ii", torch.from_numpy(iidx))
        self.register_buffer("inc_vv", torch.from_numpy((1.0 / ideg[irows]).astype(np.float32)))
        self.register_buffer("inc_deg", torch.from_numpy(ideg))
        self.register_buffer("tri_members", torch.from_numpy(data["triangles"].astype(np.int64)))
        self.n_super = int(data["triangles"].shape[0])
        self.in_lin = nn.Linear(dim, hidden)
        self.o1, self.o2 = GGNNLayer(hidden), GGNNLayer(hidden)
        self.a1, self.a2 = GGNNLayer(hidden), GGNNLayer(hidden)
        self.proj = nn.Linear(2 * hidden, dim)
        nn.init.xavier_normal_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def _adj(self) -> torch.Tensor:
        return torch.sparse_csr_tensor(self.adj_pp, self.adj_ii, self.adj_vv,
                                       size=(self.adj_pp.shape[0] - 1, self.adj_pp.shape[0] - 1))

    def _inc(self) -> torch.Tensor:
        return torch.sparse_csr_tensor(self.inc_pp, self.inc_ii, self.inc_vv,
                                       size=(self.adj_pp.shape[0] - 1, self.n_super))

    def _hyper_message(self, h: torch.Tensor, use_supernodes: bool = True) -> torch.Tensor:
        if not use_supernodes:
            return torch.zeros_like(h)
        tri = self.tri_members  # [S, 3] the member item ids
        flat = tri.reshape(-1)   # the member item ids, S*3 of them
        sup_ids = torch.arange(self.n_super, device=h.device).repeat_interleave(3)
        # item -> supernode: the member mean
        sup = torch.zeros((self.n_super, h.shape[1]), dtype=h.dtype, device=h.device)
        sup.index_add_(0, sup_ids, h[flat])
        sup = sup / 3.0
        # supernode -> item: the member's supernode states averaged by its supernode count
        msg = torch.zeros_like(h)
        msg.index_add_(0, flat, sup.repeat_interleave(3, dim=0))
        return msg / self.inc_deg.unsqueeze(1)

    def forward(self, table: torch.Tensor, use_supernodes: bool = True) -> torch.Tensor:
        # the stage-1 table arrives on the CPU from the trainer; the graph lives with the model
        x = table.to(device=self.in_lin.weight.device, dtype=torch.float32)
        h = self.in_lin(x)
        adj = self._adj()
        ho = self.o2(self.o1(h, torch.sparse.mm(adj, h)), torch.sparse.mm(adj, h))
        agg_a = torch.sparse.mm(adj, h) + self._hyper_message(h, use_supernodes)
        ha = self.a2(self.a1(h, agg_a), torch.sparse.mm(adj, h) + self._hyper_message(h, use_supernodes))
        return x + self.proj(torch.cat([ho, ha], dim=-1))
