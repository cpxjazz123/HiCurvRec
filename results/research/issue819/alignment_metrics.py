"""Issue #819 independent alignment metrics (code path).

Re-runs the forward/backward comparisons against independent references and
records the max-abs errors used by the v2 evidence.  References live in the
tree's test module (written from tllib / info_nce / the paper equations), not
in the implementation.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_mmesid_rq"
for path in (TREE, TREE / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import mme_sid  # noqa: E402
import test_mme_sid as reference  # noqa: E402
from model import RQVAE  # noqa: E402


def main() -> None:
    metrics: dict[str, float] = {}

    torch.manual_seed(3)
    source_a = torch.randn(6, 5, requires_grad=True)
    target_a = torch.randn(6, 5, requires_grad=True)
    source_b = source_a.detach().clone().requires_grad_()
    target_b = target_a.detach().clone().requires_grad_()
    loss = mme_sid.MultipleKernelMaximumMeanDiscrepancy(
        [mme_sid.GaussianKernel(alpha=0.5)])(source_a, target_a)
    loss.backward()
    expected = reference.ref_mkmmd(source_b, target_b)
    expected.backward()
    metrics["mkmmd_loss"] = float((loss - expected).abs())
    metrics["mkmmd_source_grad"] = float((source_a.grad - source_b.grad).abs().max())
    metrics["mkmmd_target_grad"] = float((target_a.grad - target_b.grad).abs().max())

    torch.manual_seed(5)
    query_a = torch.randn(8, 4, requires_grad=True)
    key_a = torch.randn(8, 4, requires_grad=True)
    query_b = query_a.detach().clone().requires_grad_()
    key_b = key_a.detach().clone().requires_grad_()
    loss = mme_sid.info_nce(query_a, key_a)
    loss.backward()
    expected = reference.ref_info_nce(query_b, key_b)
    expected.backward()
    metrics["infonce_loss"] = float((loss - expected).abs())
    metrics["infonce_query_grad"] = float((query_a.grad - query_b.grad).abs().max())
    metrics["infonce_key_grad"] = float((key_a.grad - key_b.grad).abs().max())

    torch.manual_seed(17)
    config = reference.make_config()
    model = RQVAE(config, in_dim=10, collab_dim=6)
    clone = RQVAE(config, in_dim=10, collab_dim=6)
    clone.load_state_dict(model.state_dict())
    main_x = torch.randn(7, 10)
    collab_x = torch.randn(7, 6)
    output = model(main_x, collab_x, return_latent=True)
    loss, stats, terms = mme_sid.MMELoss()(
        output[0], output[4], main_x, collab_x,
        output[1], output[5], output[9], output[10])
    loss.backward()
    ref_output = clone(main_x, collab_x, return_latent=True)
    ref_total = (
        mme_sid.RECON_WEIGHT * (reference.ref_mkmmd(ref_output[0], main_x)
                                + reference.ref_mkmmd(ref_output[4], collab_x))
        + mme_sid.QUANT_LOSS_WEIGHT * (ref_output[1] + ref_output[5])
        + mme_sid.ALIGN_WEIGHT * reference.ref_info_nce(ref_output[9], ref_output[10])
    )
    ref_total.backward()
    metrics["total_loss"] = float((loss - ref_total).abs())
    grad_errors = [
        float((parameter.grad - dict(clone.named_parameters())[name].grad).abs().max())
        for name, parameter in model.named_parameters()
    ]
    metrics["total_loss_max_parameter_grad"] = max(grad_errors)

    torch.manual_seed(11)
    rq_model = RQVAE(config, in_dim=10, collab_dim=6)
    rq_model.eval()
    rq_main = torch.randn(9, 10)
    rq_collab = torch.randn(9, 6)
    rq_output = rq_model(rq_main, rq_collab, return_latent=True)
    encoded = rq_model.encoder(rq_main)
    ref_quantized, ref_loss, ref_tokens = reference.ref_residual_rq(
        encoded, rq_model.rq.vq_layers)
    metrics["dual_rq_tokens_equal"] = float(
        int(torch.equal(rq_output[3], ref_tokens)))
    metrics["dual_rq_quantized"] = float((rq_output[9] - ref_quantized).abs().max())
    metrics["dual_rq_loss"] = float((rq_output[1] - ref_loss).abs())

    start = next(
        json.loads(line) for line in
        (Path(__file__).resolve().parent / "run/training_metrics.jsonl")
        .read_text(encoding="utf-8").splitlines()
        if '"train_start"' in line)
    metrics["steps_per_epoch"] = float(start["steps_per_epoch"])
    metrics["per_batch_optimizer_step"] = float(int(start["per_batch_optimizer_step"]))

    torch.manual_seed(4)
    codebook = torch.randn(8, 4)
    tokens = torch.tensor([[0], [0], [1], [2], [2], [2], [7], [3]])
    diagnostics = mme_sid.codebook_diagnostics(tokens, [codebook], sigma2=0.5)["levels"][0]
    counts = torch.bincount(tokens[:, 0], minlength=8).double()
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

    payload = {
        "weights": {
            "recon": mme_sid.RECON_WEIGHT,
            "quant": mme_sid.QUANT_LOSS_WEIGHT,
            "align": mme_sid.ALIGN_WEIGHT,
            "mmd_alpha": mme_sid.MMD_ALPHA,
            "infonce_temperature": mme_sid.INFONCE_TEMPERATURE,
        },
        "max_abs_errors": metrics,
        "total_loss_stats": stats,
        "total_loss_terms_are_weighted": {
            "recon_over_main_mmd": float(terms["recon"] / terms["main_mmd"]),
            "align_over_raw": float(terms["align"] / max(stats["align"], 1e-30)),
        },
    }
    output_path = Path(__file__).resolve().parent / "alignment_metrics.json"
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
