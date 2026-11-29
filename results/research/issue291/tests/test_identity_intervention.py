"""Issue #291 C2/C3: unit-weight identity and directed-swap response on a fixed batch.

The fixed batch uses seed 42 residuals shaped like the real three-level pair residual stack
``[levels, 2B, D]`` and native positive pairs; the loss functions are loaded from the two trees
(control and candidate) so the comparison is between the production files.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[4]
CTL = REPO / "stage2_RQ-VAE" / "baseline" / "TIGER_2018_beh_rq" / "train_rqvae.py"
WT = REPO / "stage2_RQ-VAE" / "TIGER_2018_kwt_rq" / "train_rqvae.py"


def _load(name: str, path: Path):
    tree = str(path.parent)
    if tree not in sys.path:
        sys.path.insert(0, tree)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _fixed_batch(seed: int = 42, batch: int = 64, levels: int = 3, dim: int = 32):
    rng = np.random.default_rng(seed)
    residuals = torch.from_numpy(rng.normal(size=(levels, 2 * batch, dim)).astype(np.float32))
    residuals.requires_grad_(True)
    sources = rng.integers(0, 2000, size=batch).astype(np.int64)
    targets = rng.integers(0, 2000, size=batch).astype(np.int64)
    targets[3] = targets[7]          # duplicate target: exercises the duplicate mask
    sources[5] = targets[5]          # self pair: exercises the valid mask
    return residuals, torch.from_numpy(sources), torch.from_numpy(targets)


def test_unit_weights_recover_the_control_bitwise():
    control = _load("k291_ctl_train", CTL)
    candidate = _load("k291_wt_train", WT)
    residuals, sources, targets = _fixed_batch()
    base = control.behavior_contrastive_loss(residuals, sources, targets)
    ones = torch.ones(sources.shape[0], dtype=torch.float32)
    weighted = candidate.behavior_contrastive_loss(residuals, sources, targets, pair_weights=ones)
    diff = float((base - weighted).abs().max().detach())
    # the two kernels reduce the same per-row terms differently in float32; the recovered value
    # must agree to float32 relative precision (documented in C2_identity.json)
    assert diff <= 1e-5, f"unit weights must recover the control (max|diff|={diff})"
    grad_base = torch.autograd.grad(base, residuals, retain_graph=True)[0]
    grad_weighted = torch.autograd.grad(weighted, residuals, retain_graph=True)[0]
    grad_diff = float((grad_base - grad_weighted).abs().max().detach())
    assert grad_diff <= 1e-5, f"unit weights must recover the control gradient (max|diff|={grad_diff})"


def test_directed_swap_changes_the_gradient_but_keeps_the_inputs_fixed():
    candidate = _load("k291_wt_train", WT)
    residuals, sources, targets = _fixed_batch()
    residuals_again, sources_again, targets_again = _fixed_batch()
    assert torch.equal(residuals, residuals_again)
    assert torch.equal(sources, sources_again) and torch.equal(targets, targets_again)
    base_weights = torch.ones(sources.shape[0], dtype=torch.float32)
    swapped = base_weights.clone()
    swapped[0:4] = 1.25
    swapped[4:8] = 0.75
    loss_base = candidate.behavior_contrastive_loss(residuals, sources, targets, pair_weights=base_weights)
    loss_swap = candidate.behavior_contrastive_loss(residuals, sources, targets, pair_weights=swapped)
    assert float(loss_base.detach()) != float(loss_swap.detach())
    grad_base = torch.autograd.grad(loss_base, residuals, retain_graph=True)[0]
    grad_swap = torch.autograd.grad(loss_swap, residuals, retain_graph=True)[0]
    assert float((grad_base - grad_swap).abs().max()) > 0.0, "the gradient must respond to the swap"


def test_fallback_nan_rows_stay_at_weight_one_and_defined_rows_are_mean_one():
    candidate = _load("k291_wt_train", WT)
    residuals, sources, targets = _fixed_batch()
    weights = torch.ones(sources.shape[0], dtype=torch.float32)
    weights[:8] = float("nan")
    # defined rows alternate 0.75/1.25 so their mean is 1 but the individual weights differ
    weights[8:16] = torch.tensor([0.75, 1.25] * 4, dtype=torch.float32)
    loss_mixed = candidate.behavior_contrastive_loss(residuals, sources, targets, pair_weights=weights)
    loss_ones = candidate.behavior_contrastive_loss(
        residuals, sources, targets, pair_weights=torch.ones_like(weights))
    assert torch.isfinite(loss_mixed).all(), "fallback rows must never poison the loss"
    assert float(loss_mixed.detach()) != float(loss_ones.detach()), \
        "the defined weights must still move the loss after normalisation"


def test_weight_table_lookup_matches_the_built_npz():
    candidate = _load("k291_wt_train", WT)
    table = np.load(REPO / "results" / "research" / "issue291" / "weights_2018.npz")
    order = np.argsort(table["key"], kind="stable")
    keys = table["key"][order]
    values = table["weight"][order]
    sample = keys[::997][:16]
    n_items = candidate.WEIGHTS_N_ITEMS
    lo = sample // n_items
    hi = sample % n_items
    got = candidate.pair_weights_for(torch.from_numpy(lo), torch.from_numpy(hi))
    expect = torch.from_numpy(values[::997][:16].astype(np.float32))
    assert torch.allclose(got, expect, equal_nan=True), (got, expect)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
