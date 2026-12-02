"""Four-rank gloo smoke for graphbone L1 initialization."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
from scipy import sparse
from torch.nn.parallel import DistributedDataParallel as DDP
from sklearn.cluster import KMeans

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphbone as G  # noqa: E402
from model import RQVAE  # noqa: E402


def main() -> None:
    dist.init_process_group(backend="gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(42)
    cfg = SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                          codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq",
                          ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)
    raw = RQVAE(cfg, in_dim=8)
    x = torch.randn(32, 8, generator=torch.Generator().manual_seed(42))
    with torch.no_grad():
        encoded = raw.encoder(x)
        km = KMeans(n_clusters=8, n_init="auto", random_state=42).fit(encoded.cpu().numpy())
        rows = []
        for left in range(32):
            for right in range(left + 1, 32):
                if (left * 7 + right * 3) % 11 == 0:
                    rows.extend(((left, right), (right, left)))
        adjacency = sparse.csr_matrix((np.ones(len(rows)), ([r[0] for r in rows], [r[1] for r in rows])),
                                      shape=(32, 32))
        centers, meta = G.build_l1_centers(
            encoded.cpu().numpy(), km.labels_, np.arange(32), adjacency, np.arange(32),
            n_clusters=8, seed=42, baseline_centers=km.cluster_centers_)
        l1 = raw.rq.vq_layers[0]
        l1.embed.weight.data.copy_(torch.as_tensor(centers, dtype=torch.float32))
        indices = torch.argmin(l1._distances(encoded), dim=-1)
        residual = encoded - l1.embed_code(indices)
        for layer in raw.rq.vq_layers[1:]:
            residual = layer.init_codebook(residual, x.device)
    model = DDP(raw)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    rec, quant_loss, _, _, _ = model(x, return_quantized=True)
    loss = rec.square().mean() + quant_loss
    loss.backward()
    optimizer.step()
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("non-finite DDP smoke loss")
    dist.barrier()
    if rank == 0:
        print("DDP_OK world=%d loss=%.8f centers=%d centers_sha=%s" % (
            world, float(loss.detach()), meta["actual_centers"], meta["centers_sha256"][:12]))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
