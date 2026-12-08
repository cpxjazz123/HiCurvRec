"""Issue #921: single-card CUDA smoke (forward/backward finite on cuda:0)."""
from __future__ import annotations

import torch


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    device = torch.device("cuda", 0)
    torch.manual_seed(42)
    layer = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.ReLU(), torch.nn.Linear(64, 8)).to(device)
    opt = torch.optim.AdamW(layer.parameters(), lr=1e-3)
    x = torch.randn(64, 32, device=device)
    y = torch.randn(64, 8, device=device)
    loss = (layer(x) - y).square().mean()
    loss.backward()
    finite = all(torch.isfinite(p.grad).all() for p in layer.parameters() if p.grad is not None)
    if not bool(torch.isfinite(loss)) or not finite:
        raise RuntimeError("non-finite CUDA smoke")
    opt.step()
    torch.cuda.synchronize()
    print("CUDA_OK device=%s loss=%.8f" % (torch.cuda.get_device_name(0), float(loss.detach())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
