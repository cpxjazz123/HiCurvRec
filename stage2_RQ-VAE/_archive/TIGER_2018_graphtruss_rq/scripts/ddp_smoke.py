"""Four-rank gloo smoke for the L2 item-by-code truss bias."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model import RQVAE  # noqa: E402


def main() -> None:
    dist.init_process_group(backend="gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(42)
    cfg = SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                          codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq",
                          ema_decay=0.99, fix_code_embs=False,
                          sk_epsilon=0.003, sk_iters=50)
    raw = RQVAE(cfg, in_dim=8)
    x = torch.randn(16, 8, generator=torch.Generator().manual_seed(42))
    ids = torch.arange(16)
    truss = torch.linspace(0.0, 1.0, 16)
    mask = torch.ones(16, dtype=torch.bool)
    raw.set_truss_prior(truss, mask, 0.01)
    with torch.no_grad():
        raw.init_codebook(x)
    model = DDP(raw)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    reconstructed, quant_loss, _, _, _ = model(x, item_ids=ids, return_quantized=True)
    loss = reconstructed.square().mean() + quant_loss
    loss.backward()
    optimizer.step()
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("non-finite DDP smoke loss")
    dist.barrier()
    if rank == 0:
        print("DDP_OK world=%d loss=%.8f" % (world, float(loss.detach())))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
