"""Issue #967: CPU gloo DDP smoke for the v38 kernel + gated L2 path (world_size=4)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import curvediff_v38 as CD  # noqa: E402
import geokernel_v38_ffl as K  # noqa: E402
import train_rqvae as T  # noqa: E402


def _graph(n: int = 16):
    edges = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (6, 7), (7, 8), (6, 8),
             (9, 10), (10, 11), (9, 11), (12, 13), (13, 14), (12, 14), (0, 3), (1, 4)]
    rows = np.array([u for u, _ in edges], dtype=np.int64)
    cols = np.array([v for _, v in edges], dtype=np.int64)
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))


def _calibration(n: int):
    rng = np.random.default_rng(9)
    return {"path": Path("synthetic"), "sha256": "0" * 64,
            "raw": rng.normal(size=(n, CD.RANK)), "valid": np.ones(n, dtype=bool),
            "item_ids": np.arange(n, dtype=np.int64),
            "curvatures": np.asarray(K.CALIBRATION_CURVATURES), "block_scales": np.ones(CD.BLOCKS),
            "content_digest": "synthetic", "gain": K.GAIN_FIXED}


def _worker(rank: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29733"
    dist.init_process_group("gloo", rank=rank, world_size=4)
    graph = _graph(); calibration = _calibration(graph.shape[0])
    out, weights, sigmas, asym = K.directed_kernel_adjacency(graph, calibration)
    assert np.isfinite(weights).all() and np.all(weights > 0)
    assert asym == int((out - out.T).nnz)
    torch.manual_seed(1)
    yu = torch.randn(32, CD.BLOCK_DIM, dtype=torch.float64, requires_grad=True)
    yv = torch.randn(32, CD.BLOCK_DIM, dtype=torch.float64)
    c = torch.zeros((), dtype=torch.float64, requires_grad=True)
    distance = CD.block_distance(yu, yv, c, torch.ones((), dtype=torch.float64)).sum()
    aux = torch.tensor(0.5, dtype=torch.float32, requires_grad=True)
    total = distance + T.l2_gated_loss(aux, 0.0)  # zero branch must not break backward
    total.backward()
    grad = yu.grad if yu.grad is not None else torch.zeros_like(yu)
    dist.all_reduce(grad, op=dist.ReduceOp.SUM)
    assert torch.isfinite(grad).all() and float(grad.abs().sum()) > 0.0
    assert aux.grad is None
    stats = torch.tensor([float(weights.sum()), float(weights.mean()), float(asym)],
                         dtype=torch.float64)
    dist.all_reduce(stats, op=dist.ReduceOp.SUM); stats = stats / 4.0
    if rank == 0:
        print(f"DDP_OK world=4 kernel_sum={float(stats[0]):.8f} "
              f"kernel_mean={float(stats[1]):.8f} asym={int(stats[2])}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(_worker, nprocs=4, join=True)
