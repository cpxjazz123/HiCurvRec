"""Two-rank gloo DDP smoke for the MotifGraphSID readout path."""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import motifgraphsid as M  # noqa: E402
from model import RQVAE  # noqa: E402
from losses import build_loss  # noqa: E402


def _ddp_worker(rank: int, world: int, init_file: str) -> None:
    dist.init_process_group(
        backend="gloo", init_method=f"file://{init_file}", rank=rank, world_size=world
    )
    try:
        cfg = SimpleNamespace(
            hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
            codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq",
            ema_decay=0.99, fix_code_embs=False, sk_epsilon=-1.0, sk_iters=-1,
        )
        torch.manual_seed(42)
        raw = RQVAE(cfg, in_dim=8)
        head = M.build_readout(8, 8)
        model = DDP(raw)
        optimizer = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=1e-3)
        generator = torch.Generator().manual_seed(42 + rank)
        batch = torch.randn(16, 8, generator=generator)
        reconstructed, quant_parts, _, tokens, quantized, quantized_levels = model(
            batch, return_quantized=True, return_levels=True
        )
        rq_loss, _ = build_loss(cfg)(reconstructed, batch, quant_parts)
        target = torch.randn(16, 8, generator=torch.Generator().manual_seed(99))
        valid = torch.ones(16, dtype=torch.bool)
        aux = M.active_prototype_residual_unit_shell_hyperbolic_structure_distillation_loss(
            head, quantized_levels, quantized, target, valid,
            raw.rq.vq_layers[0].embed.weight, tokens[:, 0], weight=0.05, eps=1e-6,
        )
        total = rq_loss + aux
        if not bool(torch.isfinite(total)):
            raise RuntimeError("non-finite two-rank loss")
        total.backward()
        codebook_grad = raw.rq.vq_layers[0].embed.weight.grad
        if codebook_grad is None or not bool(torch.isfinite(codebook_grad).all()):
            raise RuntimeError("level-1 codebook parameter has no finite gradient")
        peers = [torch.zeros_like(codebook_grad) for _ in range(world)]
        dist.all_gather(peers, codebook_grad.detach())
        for peer in peers[1:]:
            if not torch.allclose(peer, peers[0], atol=1e-6, rtol=1e-6):
                raise RuntimeError("level-1 codebook gradient diverged across ranks")

        # Capture the local head gradients and verify the trainer-style manual
        # all_reduce turns them into the exact cross-rank mean.
        gathered = []
        for parameter in head.parameters():
            if parameter.grad is None:
                raise RuntimeError("readout parameter has no gradient")
            peers = [torch.zeros_like(parameter.grad) for _ in range(world)]
            dist.all_gather(peers, parameter.grad.detach())
            expected_mean = sum(peers) / float(world)
            dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
            parameter.grad /= float(world)
            if not torch.allclose(parameter.grad, expected_mean, atol=1e-6, rtol=1e-6):
                raise RuntimeError("readout gradient all_reduce is not the cross-rank mean")
            gathered.append(expected_mean)
        if torch.nn.utils.clip_grad_norm_(
            list(model.parameters()) + list(head.parameters()), 1.0
        ).isnan():
            raise RuntimeError("non-finite gradient norm")
        optimizer.step()

        # All ranks must finish with identical readout parameters.
        for parameter in head.parameters():
            peers = [torch.zeros_like(parameter.data) for _ in range(world)]
            dist.all_gather(peers, parameter.data)
            for peer in peers[1:]:
                if not torch.allclose(peer, peers[0], atol=0.0, rtol=0.0):
                    raise RuntimeError("readout parameters diverged across ranks")
        dist.barrier()
        if rank == 0:
            print("DDP_OK world=%d loss=%.8f aux=%.8f" %
                  (world, float(total.detach()), float(aux.detach())), flush=True)
    finally:
        dist.destroy_process_group()


def test_two_rank_gloo_readout_sync(tmp_path):
    from torch.multiprocessing import start_processes

    init_file = str(tmp_path / "ddp_init")
    start_processes(_ddp_worker, args=(2, init_file), nprocs=2,
                    join=True, start_method="spawn")
