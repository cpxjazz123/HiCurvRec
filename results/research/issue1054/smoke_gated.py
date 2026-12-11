"""Issue #1054 DDP/CUDA smoke: 4-rank CPU gloo + 1-2 CUDA steps.

This is a smoke, not a training result.  It exercises the distributed/device
paths only; it does not touch the candidate trainers or write formal results.

Run with the Stage2 interpreter:
    /home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 \
        results/research/issue1054/smoke_gated.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

OUT = Path(__file__).resolve().parent
SMOKE_DIR = OUT / "smoke"
WORLD_SIZE = 4


def _model_step(device, steps=2):
    torch.manual_seed(42)
    model = nn.Linear(4, 2).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    x = torch.randn(8, 4, device=device)
    y = torch.randn(8, 2, device=device)
    initial = model.weight.detach().clone()
    losses = []
    for _ in range(steps):
        optimizer.zero_grad()
        loss = ((model(x) - y) ** 2).mean()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    changed = not torch.equal(initial, model.weight.detach())
    return losses, changed


def _gloo_worker(rank: int, world_size: int, smoke_dir: str):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29531")
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(42)
        model = nn.Linear(4, 2)
        ddp = nn.parallel.DistributedDataParallel(model)
        optimizer = torch.optim.SGD(ddp.parameters(), lr=0.1)
        x = torch.randn(8, 4)
        y = torch.randn(8, 2)
        initial = model.weight.detach().clone()
        losses = []
        for _ in range(2):
            optimizer.zero_grad()
            loss = ((ddp(x) - y) ** 2).mean()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        changed = not torch.equal(initial, model.weight.detach())
        payload = {
            "rank": rank,
            "world_size": world_size,
            "losses": losses,
            "changed": changed,
            "finite": all(value == value and abs(value) < 1e6 for value in losses),
        }
    finally:
        dist.destroy_process_group()
    Path(smoke_dir, f"gloo_rank{rank}.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    for old in SMOKE_DIR.glob("gloo_rank*.json"):
        old.unlink()
    mp.spawn(_gloo_worker, nprocs=WORLD_SIZE, args=(WORLD_SIZE, str(SMOKE_DIR)))
    rank_payloads = [
        json.loads((SMOKE_DIR / f"gloo_rank{rank}.json").read_text())
        for rank in range(WORLD_SIZE)
    ]
    gloo_ok = all(
        payload["world_size"] == WORLD_SIZE
        and payload["finite"]
        and payload["changed"]
        for payload in rank_payloads
    )

    cuda_ok = False
    cuda_losses = []
    cuda_changed = False
    if torch.cuda.is_available():
        cuda_losses, cuda_changed = _model_step(torch.device("cuda:0"))
        cuda_ok = all(value == value and abs(value) < 1e6 for value in cuda_losses) and cuda_changed

    report = {
        "schema": "genrec.issue1054.smoke/1",
        "gloo_world_size": WORLD_SIZE,
        "gloo_backend": "gloo",
        "gloo_ok": gloo_ok,
        "gloo_ranks": rank_payloads,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda_ok": bool(cuda_ok),
        "cuda_losses": cuda_losses,
        "cuda_changed": bool(cuda_changed),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    (OUT / "smoke_gated.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not gloo_ok:
        raise SystemExit("gloo smoke failed")
    if torch.cuda.is_available() and not cuda_ok:
        raise SystemExit("cuda smoke failed")


if __name__ == "__main__":
    main()
