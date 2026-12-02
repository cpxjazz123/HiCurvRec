"""Issue #476: loss and gradient receipt for equivalent L2 initialization."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphcoord as GC  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                           codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False,
                           sk_epsilon=0.003, sk_iters=50)


def _make(seed: int) -> RQVAE:
    torch.manual_seed(seed)
    return RQVAE(_cfg(), in_dim=8).eval()


def _grads(model: torch.nn.Module) -> list[float]:
    return [float(parameter.grad.detach().norm()) if parameter.grad is not None else 0.0
            for parameter in model.parameters()]


def main() -> None:
    x = torch.randn(32, 8, generator=torch.Generator().manual_seed(4))
    baseline = _make(13)
    with torch.no_grad():
        baseline.init_codebook(x)
    centers = [baseline.rq.vq_layers[level].embed.weight.detach().clone()
               for level in range(3)]
    custom = _make(13)
    with torch.no_grad():
        custom.init_codebook(x, first_centers=centers[0], second_centers=centers[1])
    for level in range(3):
        if not torch.equal(baseline.rq.vq_layers[level].embed.weight,
                           custom.rq.vq_layers[level].embed.weight):
            raise RuntimeError("equivalent L2 initialization diverged")
    baseline.train(); custom.train()
    torch.manual_seed(21); head_a = GC.build_readout(8, 8)
    torch.manual_seed(21); head_b = GC.build_readout(8, 8)
    target = torch.randn(32, 8, generator=torch.Generator().manual_seed(22))
    valid = torch.ones(32, dtype=torch.bool); valid[::5] = False
    out_a = baseline(x, return_quantized=True); out_b = custom(x, return_quantized=True)
    aux_a = GC.graph_coordinate_loss(head_a, out_a[4], target, valid, weight=0.01)
    aux_b = GC.graph_coordinate_loss(head_b, out_b[4], target, valid, weight=0.01)
    loss_a = out_a[0].square().mean() + out_a[1] + aux_a
    loss_b = out_b[0].square().mean() + out_b[1] + aux_b
    result = {"schema": "genrec.issue476.loss_invariance/1", "batch_rows": 32,
              "loss_baseline": float(loss_a.detach()), "loss_custom_init": float(loss_b.detach()),
              "loss_equal": bool(torch.equal(loss_a.detach(), loss_b.detach())),
              "quant_loss_equal": bool(torch.equal(out_a[1].detach(), out_b[1].detach())),
              "coordinate_loss_equal": bool(torch.equal(aux_a.detach(), aux_b.detach()))}
    if not (result["loss_equal"] and result["quant_loss_equal"] and result["coordinate_loss_equal"]):
        raise RuntimeError("loss path diverged")
    loss_a.backward(); loss_b.backward()
    grads_a, grads_b = _grads(baseline), _grads(custom)
    result["grad_norms_equal"] = bool(grads_a == grads_b)
    result["grad_norm_sum"] = float(sum(grads_a))
    if not result["grad_norms_equal"]:
        raise RuntimeError("gradient path diverged")
    out = TREE.parents[1] / "results" / "research" / "issue476" / "loss_invariance.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out), **result}, indent=2))


if __name__ == "__main__":
    main()
