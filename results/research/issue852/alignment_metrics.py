"""Issue #852 independent reference metrics for the QINCo v2 alignment."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_qinco3_rq"
sys.path.insert(0, str(TREE))

import train_rqvae as trainer  # noqa: E402
from losses import build_loss  # noqa: E402
from model import RQVAE  # noqa: E402
from model.layers import RQLayer  # noqa: E402

OUT = REPO / "results/research/issue852"


def config(dim=8, size=16, levels=3, blocks=4, hidden=8):
    return SimpleNamespace(hidden_sizes=(8,), codebook_num=levels, codebook_size=(size,) * levels,
                           codebook_dim=dim, dropout=0.0, beta=0.25, vq_type="qinco",
                           ema_decay=0.99, fix_code_embs=False,
                           sk_epsilon=0.003, sk_iters=2,
                           blocks=blocks, hidden=hidden)


def author_candidates(cond, previous):
    """Qinco v1 QINCoStep.decode, written independently from model_qinco.py.

    Author order is [base codeword, previous reconstruction]; the candidate's
    projection stores [previous, base], so its columns are reordered.
    """
    dim = cond.dim
    base = cond.base.weight.unsqueeze(0).expand(previous.shape[0], -1, -1)
    pairs = torch.cat([base, previous.unsqueeze(1).expand(-1, cond.size, -1)], dim=-1)
    weight = torch.cat([cond.proj.weight[:, dim:], cond.proj.weight[:, :dim]], dim=1)
    h = base + F.linear(pairs.reshape(-1, 2 * dim), weight, cond.proj.bias).view(
        previous.shape[0], cond.size, dim)
    for block in cond.blocks:
        h = h + block.mlp(h)
    return h


def build_tiny(seed=852):
    torch.manual_seed(seed)
    cfg = config()
    model = RQVAE(cfg, in_dim=8)
    model.init_codebook(torch.randn(64, 8))
    return model, cfg


def main() -> None:
    model, cfg = build_tiny()
    x = torch.randn(7, 8)
    with torch.no_grad():
        encoded = model.encoder(x)
        rq = model.rq
        base = rq.vq_layers[0]
        idx0 = torch.cdist(encoded, base.get_code_embs()).argmin(-1)
        q0 = F.embedding(idx0, base.get_code_embs())
        v1 = author_candidates(rq.vq_layers[1].cond, q0)
        idx1 = torch.cdist((encoded - q0).unsqueeze(1), v1).squeeze(1).argmin(-1)
        q1 = v1[torch.arange(7), idx1]
        v2 = author_candidates(rq.vq_layers[2].cond, q0 + q1)
        idx2 = torch.cdist((encoded - q0 - q1).unsqueeze(1), v2).squeeze(1).argmin(-1)
        q2 = v2[torch.arange(7), idx2]
        candidate_candidate = rq.vq_layers[1].cond.candidate_vectors(q0)
        out, parts, _, tokens = rq(encoded)
    candidate_error = float((candidate_candidate - v1).abs().max())
    reference_tokens = torch.stack([idx0, idx1, idx2], 1)
    selection_error = float((tokens - reference_tokens).abs().max().item())
    reconstruction_error = float((out - (q0 + q1 + q2)).abs().max())

    # The author optimises only the summed prefix MSE; QINCo parameters must not
    # receive a second signal from the project's decoder/codebook terms.
    model2, _ = build_tiny(seed=853)
    x2 = torch.randn(8, 8)
    reconstructed, parts2, _, _ = model2(x2)
    latent = model2.rq.qinco_latent
    prefix_loss = sum(F.mse_loss(prefix, latent) for prefix in model2.rq.qinco_prefixes)
    qinco_params = [parameter for name, parameter in model2.named_parameters()
                    if name.startswith(("rq.",))]
    plain = torch.autograd.grad(prefix_loss, qinco_params, retain_graph=True, allow_unused=True)
    criterion = build_loss(cfg)
    total, _ = criterion(reconstructed, x2, parts2)
    total = total + prefix_loss
    full = torch.autograd.grad(total, qinco_params, allow_unused=True)
    gradient_error = max(
        float((a - b).abs().max()) if a is not None and b is not None else
        (0.0 if a is None and b is None else float("inf"))
        for a, b in zip(plain, full))

    optimizer = torch.optim.Adam(model2.parameters(), lr=1e-4)
    steps = 0

    class Counting(torch.optim.Adam):
        def step(self, *args, **kwargs):
            nonlocal steps
            steps += 1
            return super().step(*args, **kwargs)

    optimizer = Counting(model2.parameters(), lr=1e-4)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.randn(6, 8)), batch_size=2, shuffle=False)
    stats = trainer.train_epoch(model2, loader, optimizer, torch.device("cpu"), 0.0)

    expected = {
        "optimizer": "Adam", "batch_size_per_rank": 1024, "lr": 1e-4,
        "weight_decay": 0.0, "gradient_clip": 0.0,
        "plateau_factor": 0.1, "plateau_patience": 10,
        "plateau_min_lr_factor": 1e-2, "plateau_threshold": 1e-10,
        "single_card_batch": 1024,
    }
    actual = {
        "optimizer": trainer.OPTIMIZER, "batch_size_per_rank": trainer.BATCH_SIZE_PER_RANK,
        "lr": trainer.LR, "weight_decay": trainer.WEIGHT_DECAY,
        "gradient_clip": trainer.GRADIENT_CLIP_NORM,
        "plateau_factor": trainer.PLATEAU_FACTOR,
        "plateau_patience": trainer.PLATEAU_PATIENCE,
        "plateau_min_lr_factor": trainer.PLATEAU_MIN_LR_FACTOR,
        "plateau_threshold": trainer.PLATEAU_THRESHOLD,
        "single_card_batch": trainer.SINGLE_CARD_BATCH,
    }
    parameter_errors = {key: 0.0 if actual[key] == expected[key] else 1.0 for key in expected}

    scale = json.loads((OUT / "scale_audit.json").read_text())
    sentinel = json.loads((OUT / "dynamics_sentinel.json").read_text())
    payload = {
        "candidate_vectors_error": candidate_error,
        "selection_error": selection_error,
        "reconstruction_error": reconstruction_error,
        "prefix_gradient_error": gradient_error,
        "optimizer_steps": float(steps),
        "expected_optimizer_steps": float(len(loader)),
        "batches": len(loader),
        "epoch_steps": stats["steps"],
        "parameter_errors": parameter_errors,
        "scale_audit": {"steps_per_epoch": scale["steps_per_epoch"],
                        "collision_after_1_epoch": scale["collision_after_1_epoch"]},
        "reload": sentinel["metrics"]["reload_differing_items"],
        "sentinel_metrics": sentinel["metrics"],
        "sentinel_epochs": sentinel["epochs"],
    }
    (OUT / "alignment_metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
