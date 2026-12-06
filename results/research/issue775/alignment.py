#!/usr/bin/env python3
"""Issue #775: same-input/noise/gradient alignment run.

The candidate is ``stage2_RQ-VAE/reproduce/TIGER_2018_diger_rq``; the reference
is the archived author file ``reprodce_data/code/DIGER/vq.py`` at commit
``263487334a2cec5f5570048b0499a3722d089841``.  Writes ``ALIGNMENT.json`` beside
this script.  Thresholds are recorded per behaviour; the 3-level sigma VJP uses
1e-5 because the two implementations sum the same l2 terms in a different
float32 order (observed 2.0e-6), not because the formula differs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TREE = REPO / "stage2_RQ-VAE" / "reproduce" / "TIGER_2018_diger_rq"
sys.path.insert(0, str(TREE))
sys.path.insert(0, str(TREE / "tests"))

from diger_reference import AUTHOR, DIGER_COMMIT, TAU, single_forward, three_layer_forward  # noqa: E402
from distances import build_distance  # noqa: E402
from losses import build_loss, quantization_total  # noqa: E402
from model.auto_sigma import AutoSigmaGumbel  # noqa: E402
from model.layers import RQLayer  # noqa: E402
from model.model import RQVAE  # noqa: E402

SINGLE_ATOL = 1e-6
STACK_ATOL = 1e-5
OUT = HERE / "ALIGNMENT.json"
ARTIFACT = str(OUT.relative_to(REPO))


def err(actual, expected) -> float:
    if torch.is_tensor(actual):
        return float((actual - expected).abs().max().item())
    return float(abs(actual - expected))


def add(behaviors, name, actual, expected, threshold, input_desc, reference_desc,
        candidate_desc):
    value = err(actual, expected)
    behaviors.append({
        "name": name,
        "input": input_desc,
        "reference": reference_desc,
        "candidate": candidate_desc,
        "max_abs_error": value,
        "threshold": threshold,
        "passed": bool(value <= threshold),
        "artifact": ARTIFACT,
    })
    return value


def candidate_single(logits, sigma, seed, *, hard, training=True):
    module = AutoSigmaGumbel({"initial_sigma": 1.0})
    module.sigma.data.fill_(float(sigma))
    module.train(training)
    torch.manual_seed(seed)
    ret, sigma_value = module(logits, tau=TAU, hard=hard, dim=-1)
    return ret, sigma_value, module


def config(dim, size):
    return SimpleNamespace(
        codebook_num=3, codebook_dim=dim, codebook_size=(size, size, size),
        beta=0.25, vq_type="diger", ema_decay=0.99, fix_code_embs=False,
        sk_epsilon=0.0, sk_iters=0,
    )


def main() -> int:
    behaviors: list[dict] = []
    report: dict = {"candidate_tree": str(TREE.relative_to(REPO)),
                    "reference": f"repo@commit::{DIGER_COMMIT}::vq.py::AutoSigmaGumbel",
                    "tau": TAU, "behaviors": behaviors}

    # --- single AutoSigmaGumbel: hard / soft / eval -------------------------
    torch.manual_seed(1101)
    base = torch.randn(9, 17)
    up = torch.randn(9, 17)
    for hard, label, seed, sigma in ((True, "hard", 123, 1.0), (False, "soft", 321, 0.75)):
        ref_logits = base.clone().requires_grad_(True)
        cand_logits = base.clone().requires_grad_(True)
        ref_ret, ref_sigma, ref_mod = single_forward(ref_logits, sigma, seed, hard=hard)
        cand_ret, cand_sigma, cand_mod = candidate_single(cand_logits, sigma, seed, hard=hard)
        add(behaviors, f"single.train.{label}.forward", cand_ret, ref_ret, SINGLE_ATOL,
            "9x17 logits, sigma fixed, same RNG seed (same Gumbel tensor)",
            "author AutoSigmaGumbel.forward", "model.auto_sigma.AutoSigmaGumbel.forward")
        add(behaviors, f"single.train.{label}.sigma", cand_sigma, ref_sigma, SINGLE_ATOL,
            "same learned sigma parameter", "author sigma return", "candidate sigma return")
        (ref_ret * up).sum().backward()
        (cand_ret * up).sum().backward()
        add(behaviors, f"single.train.{label}.logits_grad", cand_logits.grad,
            ref_logits.grad, SINGLE_ATOL, "fixed upstream 9x17 gradient",
            "author VJP", "candidate VJP")
        add(behaviors, f"single.train.{label}.sigma_grad", cand_mod.sigma.grad,
            ref_mod.sigma.grad, SINGLE_ATOL, "same upstream gradient",
            "author d/dsigma", "candidate d/dsigma")

    torch.manual_seed(1102)
    eval_logits = torch.randn(6, 11)
    ref_ret, ref_sigma, _ = single_forward(eval_logits.clone(), 1.0, 999, hard=True,
                                           training=False)
    cand_ret, cand_sigma, _ = candidate_single(eval_logits.clone(), 1.0, 999, hard=True,
                                               training=False)
    add(behaviors, "single.eval.deterministic", cand_ret, ref_ret, 0.0,
        "eval logits (no noise)", "author argmax one-hot", "candidate argmax one-hot")
    add(behaviors, "single.eval.sigma", cand_sigma, ref_sigma, 0.0,
        "eval mode", "author sigma", "candidate sigma")

    # --- uncertainty loss ---------------------------------------------------
    worst_value = 0.0
    worst_grad = 0.0
    for task_value in (0.5, 1.999, 2.0, 5.0):
        for sigma_value in (-1.0, 0.0, 1.0):
            task = torch.tensor(task_value)
            ref_sigma = torch.tensor(sigma_value, requires_grad=True)
            cand_sigma = torch.tensor(sigma_value, requires_grad=True)
            ref = AUTHOR.AutoSigmaGumbel.compute_uncertainty_loss(task, ref_sigma)
            cand = AutoSigmaGumbel.compute_uncertainty_loss(task, cand_sigma)
            worst_value = max(worst_value, err(cand, ref))
            ref.backward()
            cand.backward()
            worst_grad = max(worst_grad, err(cand_sigma.grad, ref_sigma.grad))
    behaviors.append({
        "name": "uncertainty.dual_segment.loss",
        "input": "task_loss in {0.5,1.999,2.0,5.0} x sigma in {-1,0,1}",
        "reference": "author compute_uncertainty_loss",
        "candidate": "model.auto_sigma.compute_uncertainty_loss",
        "max_abs_error": worst_value, "threshold": 1e-7,
        "passed": bool(worst_value <= 1e-7), "artifact": ARTIFACT,
    })
    behaviors.append({
        "name": "uncertainty.dual_segment.sigma_grad",
        "input": "same grid, d/dsigma",
        "reference": "author compute_uncertainty_loss", "candidate": "candidate",
        "max_abs_error": worst_grad, "threshold": 1e-7,
        "passed": bool(worst_grad <= 1e-7), "artifact": ARTIFACT,
    })

    # --- 3-level residual stack --------------------------------------------
    torch.manual_seed(2101)
    batch, dim, size = 6, 8, 16
    x_base = torch.randn(batch, dim)
    books_base = [torch.randn(size, dim) for _ in range(3)]
    sigmas = [1.0, 0.5, -0.25]
    upstream = torch.randn(batch, dim)

    ref_x = x_base.clone().requires_grad_(True)
    ref_books = [book.clone() for book in books_base]
    ref_rq, ref_xq, ref_loss, ref_idx, ref_sigma = three_layer_forward(
        ref_x, ref_books, sigmas, 2026)

    cand_x = x_base.clone().requires_grad_(True)
    rq = RQLayer(config(dim, size), distance=build_distance())
    for layer, book, sigma in zip(rq.vq_layers, books_base, sigmas):
        layer.embed.weight.data.copy_(book)
        layer.auto_sigma_module.sigma.data.fill_(float(sigma))
    rq.train()
    torch.manual_seed(2026)
    cand_xq, parts, _, cand_idx = rq(cand_x)
    cand_loss = quantization_total(parts, 0.25)
    cand_sigma = rq.mean_sigma()

    add(behaviors, "stack.forward.x_q", cand_xq, ref_xq, STACK_ATOL,
        "same x, 3 codebooks, sigmas [1,.5,-.25], same RNG seed",
        "author ResidualVectorQuantizer", "model.layers.RQLayer(diger)")
    add(behaviors, "stack.forward.loss", cand_loss, ref_loss, STACK_ATOL,
        "same VQ loss path", "author codebook+beta*commitment", "candidate parts registry")
    add(behaviors, "stack.forward.sigma", cand_sigma, ref_sigma, STACK_ATOL,
        "mean of the three learned sigmas", "author mean_sigma", "candidate mean_sigma()")
    idx_diff = int((cand_idx != ref_idx).sum().item())
    behaviors.append({
        "name": "stack.forward.indices",
        "input": "same stack forward",
        "reference": "author sampled hard indices", "candidate": "candidate indices",
        "max_abs_error": idx_diff, "threshold": 0.0,
        "passed": idx_diff == 0, "artifact": ARTIFACT,
    })

    (ref_xq * upstream).sum().add(ref_loss).backward()
    (cand_xq * upstream).sum().add(cand_loss).backward()
    add(behaviors, "stack.backward.input_grad", cand_x.grad, ref_x.grad, STACK_ATOL,
        "fixed upstream 6x8 gradient + VQ loss", "author VJP", "candidate VJP")
    for level in range(3):
        ref_book_grad = ref_rq.vq_layers[level].embedding.weight.grad
        ref_sigma_grad = ref_rq.vq_layers[level].auto_sigma_module.sigma.grad
        add(behaviors, f"stack.backward.codebook{level}_grad",
            rq.vq_layers[level].embed.weight.grad, ref_book_grad, STACK_ATOL,
            "same codebook and upstream", "author VJP", "candidate VJP")
        add(behaviors, f"stack.backward.sigma{level}_grad",
            rq.vq_layers[level].auto_sigma_module.sigma.grad, ref_sigma_grad,
            STACK_ATOL, "same sigma and upstream", "author VJP", "candidate VJP")

    # --- real RQVAE path: sigma reaches the parameter ----------------------
    torch.manual_seed(3101)
    real_cfg = SimpleNamespace(
        hidden_sizes=(12, 8), codebook_num=3, codebook_size=(16, 16, 16),
        codebook_dim=4, dropout=0.0, beta=0.25, vq_type="diger",
        ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.0, sk_iters=0,
    )
    model = RQVAE(real_cfg, in_dim=10, distance=build_distance())
    model.train()
    real_x = torch.randn(9, 10)
    reconstructed, real_parts, _, real_tokens = model(real_x)
    real_loss, _ = build_loss(real_cfg)(reconstructed, real_x, real_parts)
    real_loss = real_loss + model.uncertainty_loss(real_loss)
    real_loss.backward()
    real_sigma = model.rq.vq_layers[0].auto_sigma_module.sigma
    finite = bool(torch.isfinite(real_loss) and torch.isfinite(real_sigma.grad).all()
                  and float(real_sigma.grad.abs().sum()) > 0)
    behaviors.append({
        "name": "real_path.rqvae_sigma_grad",
        "input": "RQVAE encoder -> 3 DIGER levels -> task loss + uncertainty loss",
        "reference": "issue #775 section 3.2 real forward/backward",
        "candidate": "model.RQVAE.forward + uncertainty_loss",
        "max_abs_error": 0.0 if finite else 1.0, "threshold": 0.0,
        "passed": finite, "artifact": ARTIFACT,
    })

    report["all_passed"] = all(row["passed"] for row in behaviors)
    report["max_abs_error"] = max(row["max_abs_error"] for row in behaviors)
    report["behavior_count"] = len(behaviors)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_passed": report["all_passed"],
                      "behaviors": len(behaviors),
                      "max_abs_error": report["max_abs_error"],
                      "out": str(OUT)}, indent=2))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
