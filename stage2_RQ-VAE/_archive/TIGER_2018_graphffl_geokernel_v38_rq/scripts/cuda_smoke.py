"""Issue #967: single-card CUDA smoke for the v38 curvature and gated L2 path."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import curvediff_v38 as CD  # noqa: E402
import train_rqvae as T  # noqa: E402


def main() -> int:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available on the single-card host")
    device = torch.device("cuda")
    torch.manual_seed(0)
    yu = torch.randn(4096, CD.BLOCK_DIM, device=device, dtype=torch.float32, requires_grad=True)
    yv = torch.randn(4096, CD.BLOCK_DIM, device=device, dtype=torch.float32)
    c = torch.tensor(0.6, device=device, dtype=torch.float32, requires_grad=True)
    distance = CD.block_distance(yu, yv, c, torch.tensor(0.98, device=device))
    aux = distance.mean()
    total = aux + T.l2_gated_loss(aux, 0.19803038547465807)
    total.backward()
    assert torch.isfinite(distance).all()
    assert yu.grad is not None and float(yu.grad.abs().sum()) > 0.0
    assert c.grad is not None and float(c.grad.abs().sum()) > 0.0
    print(f"CUDA_OK device={torch.cuda.get_device_name(0)} loss={float(total.detach()):.8f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
