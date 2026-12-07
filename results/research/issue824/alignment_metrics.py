"""Issue #824 independent alignment metrics for LETTER (code path).

Re-runs the formula comparisons against independent references and records the
max-abs errors for the v2 evidence.  The references are written here from the
official LETTER code, not imported from the implementation.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_letter5_rq"
for path in (TREE, TREE / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import letter2 as l2  # noqa: E402
import test_letter5 as fixture  # noqa: E402
import train_rqvae as entry  # noqa: E402


def manual_quant(model, emb, ids, mu=0.25):
    z = model.encoder(emb[ids])
    residual = z
    total = 0.0
    for layer in model.rq.vq_layers:
        code = layer.embed.weight
        distances = (residual.pow(2).sum(1, keepdim=True)
                     - 2 * residual @ code.t()
                     + code.pow(2).sum(1, keepdim=True).t())
        picked = code[torch.argmin(distances, dim=-1)]
        total = total + (F.mse_loss(picked, residual.detach())
                         + mu * F.mse_loss(residual, picked.detach()))
        residual = residual - picked
    return total / len(model.rq.vq_layers)


def manual_diversity(model, tokens, labels, seed=42):
    rng = np.random.default_rng(seed)
    total = 0.0
    for level, layer in enumerate(model.rq.vq_layers):
        code = layer.embed.weight
        indices = tokens[:, level]
        x_q = layer.embed(indices)
        positives = []
        for i in indices.tolist():
            members = np.nonzero(labels == labels[i])[0]
            others = [int(m) for m in members if int(m) != int(i)]
            positives.append(others[int(rng.integers(len(others)))])
        logits = x_q @ code.t()
        mask = torch.zeros_like(logits)
        mask[torch.arange(len(indices)), indices] = 1e12
        total = total + F.cross_entropy(logits - mask,
                                        torch.tensor(positives, device=logits.device))
    return total / len(model.rq.vq_layers)


def main() -> None:
    metrics: dict[str, float] = {}
    torch.manual_seed(0)
    model, emb, ids = fixture._sample()
    aux = fixture._aux(model, emb)
    labels = aux._labels[id(model.rq.vq_layers[0])]
    reconstructed, parts, _, tokens, quantized = fixture._forward(model, emb, ids)

    metrics["reconstruction_mse"] = abs(
        float(F.mse_loss(reconstructed, emb[ids]))
        - float(((reconstructed - emb[ids]) ** 2).mean()))

    candidate_base, components = entry.CRITERION(reconstructed, emb[ids], parts)
    metrics["quantization"] = abs(float(components["quantization"])
                                  - float(manual_quant(model, emb, ids)))

    with torch.no_grad():
        ref_collab = F.cross_entropy(
            (quantized @ aux.proj_weight.t()) @ aux.collab[ids].t(),
            torch.arange(len(ids)))
        candidate_collab = l2.collab_loss(quantized, aux.collab[ids], aux.proj_weight)
    metrics["collab"] = abs(float(candidate_collab) - float(ref_collab))

    div_ref = manual_diversity(model, tokens, labels)
    rng = np.random.default_rng(42)
    div_sum = 0.0
    for level, layer in enumerate(model.rq.vq_layers):
        div_sum = div_sum + l2.level_diversity(None, layer, tokens[:, level], labels, rng)
    metrics["diversity"] = abs(float(div_sum / len(model.rq.vq_layers)) - float(div_ref))

    aux_loss, stats, terms = aux.auxiliary_loss(
        model, ids, quantized, tokens, epoch=1)
    total = candidate_base + aux_loss
    metrics["collab_weight"] = abs(float(terms["collab"])
                                   - float(l2.COEFF_COLLAB * ref_collab))
    metrics["div_weight"] = abs(float(terms["div"])
                                - float(l2.COEFF_DIV * div_ref))
    metrics["total"] = abs(float(total)
                           - float(candidate_base + l2.COEFF_COLLAB * ref_collab
                                   + l2.COEFF_DIV * div_ref))

    codebook = torch.randn(8, 4, generator=torch.Generator().manual_seed(4))
    tokens_small = torch.tensor([[0], [0], [1], [2], [2], [2], [7], [3]])
    diagnostics = l2.codebook_diagnostics(tokens_small, [codebook], sigma2=0.5)["levels"][0]
    counts = torch.bincount(tokens_small[:, 0], minlength=8).double()
    prior = counts / counts.sum()
    centers = codebook.double()
    distances = (centers[:, None, :] - centers[None, :, :]).pow(2).sum(-1)
    overlap = (prior[:, None] * prior[None, :]
               * torch.exp(-distances / (4.0 * 0.5))).sum()
    entropy = -(prior[prior > 0] * prior[prior > 0].log()).sum()
    metrics["diagnostics_o_pi"] = abs(diagnostics["O_pi"] - float(overlap))
    metrics["diagnostics_keff"] = abs(diagnostics["K_eff"] - float(1.0 / overlap))
    metrics["diagnostics_perplexity"] = abs(diagnostics["perplexity"]
                                            - float(entropy.exp()))

    metrics_path = REPO / "results/research/issue824/run/training_metrics.jsonl"
    rows = [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
    start = next(row for row in rows if row.get("event") == "train_start")
    metrics["steps_per_epoch"] = float(start["steps_per_epoch"])
    metrics["per_batch_optimizer_step"] = float(int(start["per_batch_optimizer_step"]))

    payload = {
        "coefficients": {
            "collab_alpha": l2.COEFF_COLLAB,
            "diversity_beta": l2.COEFF_DIV,
            "commitment_mu": 0.25,
        },
        "max_abs_errors": metrics,
        "base_loss": float(candidate_base),
        "total": float(total),
        "stats": stats,
    }
    output = Path(__file__).resolve().parent / "alignment_metrics.json"
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
