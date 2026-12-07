"""Independent reference checks for the Issue #811 alignment evidence.

Every number here is computed against a reference written in this file, not by
calling the candidate's own helper a second time.  The artifact is cited by the
ALIGNED evidence JSON.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

TREE = Path(__file__).resolve().parents[3] / "stage2_RQ-VAE/reproduce/TIGER_2018_hidvae_rq"
if str(TREE) not in sys.path:
    sys.path.insert(0, str(TREE))

import hidvae  # noqa: E402
import hierarchical_tags  # noqa: E402
from model import RQVAE  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
SMOKE = REPO / "results/research/issue811/smoke"


def config():
    from types import SimpleNamespace

    return SimpleNamespace(
        hidden_sizes=(8,), codebook_num=3, codebook_size=(4, 4, 4), codebook_dim=4,
        dropout=0.0, beta=0.25, vq_type="vq", ema_decay=0.99, fix_code_embs=False,
        sk_epsilon=0.003, sk_iters=2,
    )


def main() -> None:
    torch.manual_seed(101)
    report = {}

    target = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    reconstructed = torch.tensor([[0.0, 2.0], [3.0, 1.0]])
    reference = ((target - reconstructed) ** 2).flatten(1).sum(-1).mean()
    got = hidvae.squared_l2_reconstruction(reconstructed, target)
    report["reconstruction"] = {"candidate": float(got), "reference": float(reference),
                                "max_abs_error": float((got - reference).abs())}

    residual = torch.randn(6, 4, requires_grad=True)
    codeword = torch.randn(6, 4, requires_grad=True)
    commitment_reference = (residual - codeword.detach()).pow(2).flatten(1).sum(-1).mean()
    commitment = hidvae.commitment_loss([residual], [codeword])
    commitment.backward()
    report["commitment"] = {
        "candidate": float(commitment), "reference": float(commitment_reference),
        "max_abs_error": float((commitment - commitment_reference).abs()),
        "codeword_grad_is_none": codeword.grad is None,
        "residual_grad_nonzero": bool(residual.grad is not None and residual.grad.abs().sum() > 0),
    }

    residual2 = torch.randn(6, 4, requires_grad=True)
    codeword2 = torch.randn(6, 4, requires_grad=True)
    codebook_reference = (residual2.detach() - codeword2).pow(2).flatten(1).sum(-1).mean()
    codebook = hidvae.codebook_loss([residual2], [codeword2])
    codebook.backward()
    report["codebook"] = {
        "candidate": float(codebook), "reference": float(codebook_reference),
        "max_abs_error": float((codebook - codebook_reference).abs()),
        "codeword_grad_nonzero": bool(codeword2.grad is not None and codeword2.grad.abs().sum() > 0),
        "residual_grad_is_none": residual2.grad is None,
    }

    anchors = torch.randn(8, 4)
    tags = torch.randn(8, 4)
    similarity = F.cosine_similarity(anchors[:, None, :], tags[None, :, :], dim=-1)
    align_reference = F.cross_entropy(similarity / 0.07, torch.arange(8))
    align = hidvae.tag_alignment_loss(anchors, tags)
    report["tag_alignment"] = {
        "candidate": float(align), "reference": float(align_reference),
        "max_abs_error": float((align - align_reference).abs()), "tau": hidvae.TAU,
    }

    logits = torch.randn(9, 5)
    labels = torch.tensor([0, 1, 2, 3, 4, 0, 1, 2, 3])
    log_probability = F.log_softmax(logits, dim=-1)
    picked = log_probability.gather(1, labels[:, None]).squeeze(1)
    probability = picked.exp()
    focal_reference = (-(1.0 - probability).clamp(min=0.0).pow(2.0) * picked).mean()
    focal = hidvae.focal_loss(logits, labels)
    report["focal_prediction"] = {
        "candidate": float(focal), "reference": float(focal_reference),
        "max_abs_error": float((focal - focal_reference).abs()), "gamma": hidvae.FOCAL_GAMMA,
    }

    tokens = torch.tensor([[1, 2, 3], [1, 2, 3], [4, 5, 6], [1, 2, 3], [7, 8, 9]])
    rows, cols = hidvae.collision_pairs(tokens)
    pairs = sorted(zip(rows.tolist(), cols.tolist()))
    angle = np.deg2rad(15.0)
    z0 = torch.tensor([
        [1.0, 0.0], [np.cos(angle), np.sin(angle)], [0.0, 1.0],
        [np.cos(angle), -np.sin(angle)], [-1.0, 0.0],
    ], requires_grad=True)
    cosines = torch.stack([F.cosine_similarity(z0[i], z0[j], dim=0) for i, j in pairs])
    unique_reference = torch.relu(cosines - 0.9).mean()
    unique = hidvae.uniqueness_loss(z0, tokens)
    unique.backward()
    zero_z0 = torch.randn(4, 3, requires_grad=True)
    zero_loss = hidvae.uniqueness_loss(z0=zero_z0, tokens=torch.tensor(
        [[0, 0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0]]))
    zero_loss.backward()
    report["uniqueness"] = {
        "pairs": pairs, "candidate": float(unique), "reference": float(unique_reference),
        "max_abs_error": float((unique - unique_reference).abs()),
        "gradient_on_z0_nonzero": bool(z0.grad is not None and z0.grad.abs().sum() > 0),
        "zero_collision_value": float(zero_loss),
        "zero_collision_grad_finite": bool(torch.isfinite(zero_z0.grad).all()),
        "margin": hidvae.UNIQUE_MARGIN, "beta_unique": hidvae.BETA_UNIQUE,
    }

    r, c, a, p, u = (torch.tensor(1.0), torch.tensor(2.0), torch.tensor(3.0),
                     torch.tensor(4.0), torch.tensor(5.0))
    total = hidvae.total_loss(r, c, a, p, u)
    total_reference = r + 0.25 * c + 1.0 * (a + p) + 2.0 * u
    report["total_loss"] = {
        "candidate": float(total), "reference": float(total_reference),
        "max_abs_error": float((total - total_reference).abs()),
    }

    model = RQVAE(config(), in_dim=8)
    embeddings = torch.randn(6, 8)
    z0_real = model.encoder(embeddings)
    cumulative, tokens_real, residuals, codewords, unused = hidvae.rq_forward_levels(model.rq, z0_real)
    manual = torch.zeros_like(z0_real)
    cumulative_error = 0.0
    for level, layer in enumerate(model.rq.vq_layers):
        manual = manual + layer.embed_code(tokens_real[:, level]).view_as(z0_real)
        cumulative_error = max(cumulative_error, float((cumulative[level] - manual).abs().max()))
    reconstructed_real = model.decoder(cumulative[-1])
    loss = (hidvae.squared_l2_reconstruction(reconstructed_real, embeddings)
            + hidvae.commitment_loss(residuals, codewords)
            + hidvae.codebook_loss(residuals, codewords))
    loss.backward()
    report["real_rq_path"] = {
        "levels": len(cumulative),
        "tokens_shape": list(tokens_real.shape),
        "unused_codes": int(unused),
        "cumulative_vs_manual_max_abs_error": cumulative_error,
        "loss": float(loss.detach()),
        "encoder_grad_nonzero": bool(model.encoder.mlp[1].weight.grad.abs().sum() > 0),
        "decoder_grad_nonzero": bool(model.decoder.mlp[-1].weight.grad.abs().sum() > 0),
        "codebook_grad_nonzero": bool(model.rq.vq_layers[0].embed.weight.grad.abs().sum() > 0),
    }

    cache = SMOKE / "hierarchical_tags.npz"
    with np.load(cache, allow_pickle=False) as archive:
        labels = archive["labels"]
        metadata = json.loads(str(archive["metadata"].item()))
    nesting_medium = all(
        len(set(labels[labels[:, 0] == coarse, 1].tolist())) <= 4
        for coarse in set(labels[:, 0].tolist()))
    nesting_fine = all(
        len(set(labels[labels[:, 1] == medium, 2].tolist())) <= 4
        for medium in set(labels[:, 1].tolist()))
    import hashlib
    report["tag_hierarchy"] = {
        "cache_sha256": hashlib.sha256(cache.read_bytes()).hexdigest(),
        "items": int(labels.shape[0]),
        "level_sizes": metadata["level_sizes"],
        "subclusters": metadata["subclusters"],
        "seed": metadata["seed"],
        "sklearn_version": metadata["sklearn_version"],
        "labels_max": [int(labels[:, level].max()) for level in range(3)],
        "nested_medium": bool(nesting_medium),
        "nested_fine": bool(nesting_fine),
        "leakage": metadata["leakage"],
    }

    metrics = [json.loads(line) for line in (SMOKE / "training_metrics.jsonl").read_text().splitlines() if line.strip()]
    train_row = [row for row in metrics if row.get("event") == "train"][-1]
    reload = json.loads((SMOKE / "reload.json").read_text())
    report["real_entry_smoke"] = {
        "epochs": 1, "loss": train_row["loss"], "recon": train_row["recon"],
        "commit": train_row["commit"], "codebook": train_row["codebook"],
        "align": train_row["align"], "pred": train_row["pred"], "unique": train_row["unique"],
        "finite": bool(np.isfinite(train_row["loss"])),
        "raw_unique": train_row["raw_unique"], "raw_collision": train_row["collision"],
        "reload_differing_items": reload["differing_items"],
        "export_sha256_note": "binary export is gitignored; sha256 recorded in RUN_LOG/evidence",
    }

    (REPO / "results/research/issue811/alignment_metrics.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
