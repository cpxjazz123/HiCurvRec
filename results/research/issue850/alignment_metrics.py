"""Issue #850 independent metrics for the Rotation-Trick alignment evidence."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_rot2_rq"
for path in (TREE, TREE / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import train_rqvae as trainer  # noqa: E402
from model import RQVAE  # noqa: E402
from model.rot import RotationSTE  # noqa: E402
import test_per_batch_and_audit as fixture  # noqa: E402


def reference_rotation_vjp(e, q, grad):
    """Author VQVAE rot branch VJP (src/models/vq_vae.py L104-156), float64."""
    eps = 1e-6
    ne, nq = e.norm(dim=-1, keepdim=True), q.norm(dim=-1, keepdim=True)
    u = e / (ne + eps)
    qn = q / (nq + eps)
    s = u + qn
    ns = s.norm(dim=-1, keepdim=True)
    w = torch.where(ns > 0, s / ns.clamp_min(torch.finfo(s.dtype).tiny),
                    torch.zeros_like(s))
    scale = nq / (ne + eps)
    g = grad - 2 * (grad * w).sum(-1, keepdim=True) * w
    g = g + 2 * (grad * qn).sum(-1, keepdim=True) * u
    return scale * g


def main() -> None:
    metrics: dict[str, float] = {}
    torch.manual_seed(850)

    # 1. rotation VJP vs the author's formula (normal pairs)
    e = torch.randn(16, 32, dtype=torch.float64, requires_grad=True)
    q = torch.randn(16, 32, dtype=torch.float64)
    grad = torch.randn(16, 32, dtype=torch.float64)
    RotationSTE.apply(e, q).backward(grad)
    metrics["rotation_vjp"] = float((e.grad - reference_rotation_vjp(e.detach(), q, grad)).abs().max())

    # 2. hard forward is the nearest code
    from model.layers import RotVQLayer
    layer = RotVQLayer(16, 8)
    x = torch.randn(7, 8)
    with torch.no_grad():
        idx = torch.cdist(x, layer.get_code_embs()).argmin(-1)
        out, _, _, tokens = layer(x)
    metrics["hard_forward"] = float((out - layer.get_code_embs()[idx]).abs().max())
    metrics["hard_tokens"] = float((tokens != idx).sum())

    # 3. decoder sees the cumulative hard Q (no parallel rotation branch)
    model = RQVAE(fixture.tiny_config(), in_dim=8)
    model.init_codebook(torch.randn(64, 8))
    x = torch.randn(5, 8)
    with torch.no_grad():
        quantized, _, _, _ = model.rq(model.encoder(x))
        expected = model.decoder(quantized)
        reconstructed, _, _, _ = model(x)
    metrics["single_rotation_branch"] = float((reconstructed - expected).abs().max())

    # 4. per-batch optimiser/scheduler steps on the real train_epoch
    _, optimizer, scheduler, stats = fixture.run_epoch()
    metrics["optimizer_steps"] = float(abs(optimizer.steps - 3))
    metrics["scheduler_steps"] = float(abs(scheduler.last_epoch - 3))
    metrics["epoch_steps"] = float(abs(stats["steps"] - 3))

    # 5. author parameter alignment
    metrics["batch_size"] = float(abs(trainer.BATCH_SIZE_PER_RANK - 256))
    metrics["lr"] = float(abs(trainer.LR - 1e-4))
    metrics["weight_decay"] = float(abs(trainer.WEIGHT_DECAY - 1e-4))
    metrics["beta"] = float(abs(trainer.BETA - 1.0))
    metrics["adam_betas"] = float(abs(trainer.ADAM_BETAS[0] - 0.9) + abs(trainer.ADAM_BETAS[1] - 0.99))
    metrics["warmup_steps"] = float(abs(trainer.WARMUP_STEPS - 3000))
    metrics["decay_steps"] = float(abs(trainer.DECAY_STEPS - 50000))
    metrics["min_lr_factor"] = float(abs(trainer.MIN_LR_FACTOR - 0.5))

    # 6. reload and diagnostics from the real entry artifacts
    reload_payload = json.loads((Path(__file__).resolve().parent / "sentinel/reload.json").read_text())
    metrics["reload_differing_items"] = float(reload_payload["differing_items"])
    sentinel = json.loads((Path(__file__).resolve().parent / "dynamics_sentinel.json").read_text())
    metrics["keff_identity"] = max(
        abs(level["K_eff"] * level["O_pi"] - 1.0)
        for level in sentinel["metrics"]["level_metrics"])

    payload = {
        "max_abs_errors": metrics,
        "author_constants": {
            "batch_size": 256,
            "n_accumulate": 8,
            "lr": 1e-4,
            "weight_decay": 1e-4,
            "adam_betas": [0.9, 0.99],
            "beta": 1.0,
            "warmup_steps": 3000,
            "decay_steps": 50000,
            "min_lr_factor": 0.5,
        },
        "candidate_constants": {
            "batch_size": trainer.BATCH_SIZE_PER_RANK,
            "lr": trainer.LR,
            "weight_decay": trainer.WEIGHT_DECAY,
            "adam_betas": list(trainer.ADAM_BETAS),
            "beta": trainer.BETA,
            "warmup_steps": trainer.WARMUP_STEPS,
            "decay_steps": trainer.DECAY_STEPS,
            "min_lr_factor": trainer.MIN_LR_FACTOR,
        },
        "scale_audit": json.loads((Path(__file__).resolve().parent / "scale_audit.json").read_text()),
        "sentinel": sentinel,
        "reload": reload_payload,
        "inputs": {
            "author_commit": "99104924a2a61d393be30567ee8a47b350050622",
            "author_files": [
                "reprodce_data/code/rotation_trick/src/models/vq_vae.py",
                "reprodce_data/code/rotation_trick/src/scripts.sh",
                "reprodce_data/code/rotation_trick/src/train_utils/utils.py",
                "reprodce_data/code/rotation_trick/src/train_utils/schedulers.py",
            ],
        },
    }
    output = Path(__file__).resolve().parent / "alignment_metrics.json"
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
