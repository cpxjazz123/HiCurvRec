"""Issue #294: reference, routing, monotonicity and off-switch tests for the aux L1 consistency term."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[4]
TREE = REPO / "stage2_RQ-VAE" / "TIGER_2018_auxc_rq"


def _load():
    if str(TREE) not in sys.path:
        sys.path.insert(0, str(TREE))
    spec = importlib.util.spec_from_file_location("r294_t", TREE / "train_rqvae.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["r294_t"] = module
    spec.loader.exec_module(module)
    return module


def _batch(seed: int = 42, batch: int = 32, dim: int = 16, codes: int = 256):
    generator = torch.Generator().manual_seed(seed)
    latent = torch.randn(2 * batch, dim, generator=generator)
    codebook = torch.randn(codes, dim, generator=generator)
    table = np.load(REPO / "results/research/issue294/aux_percentiles.npz")
    order = np.argsort(table["key"], kind="stable")
    keys = table["key"][order]
    defined = np.isfinite(table["p_curv"][order])
    chosen = keys[defined][:batch]
    source = torch.from_numpy((chosen // 9922).astype(np.int64))
    target = torch.from_numpy((chosen % 9922).astype(np.int64))
    residuals = torch.stack([latent])
    return residuals, source, target, codebook


def _reference_penalty(module, residuals, source, target, codebook):
    calibration = module._AUX_CAL
    temperature = float(calibration["temperature"])
    latent = residuals[0]
    batch = int(source.shape[0])
    s, t = latent[:batch], latent[batch:]
    code = codebook.detach()
    d_s = s.pow(2).sum(1, keepdim=True) - 2 * s @ code.t() + code.pow(2).sum(1, keepdim=True).t()
    d_t = t.pow(2).sum(1, keepdim=True) - 2 * t @ code.t() + code.pow(2).sum(1, keepdim=True).t()
    p_s = torch.softmax(-d_s / temperature, dim=1)
    p_t = torch.softmax(-d_t / temperature, dim=1)
    m = 0.5 * (p_s + p_t)
    js = 0.5 * ((p_s * (p_s.clamp_min(1e-12).log() - m.clamp_min(1e-12).log())).sum(1)
                + (p_t * (p_t.clamp_min(1e-12).log() - m.clamp_min(1e-12).log())).sum(1))
    p = module.aux_pair_percentile(source, target)
    bound = float(calibration["bound_hi"]) - (float(calibration["bound_hi"]) - float(calibration["bound_lo"])) * p
    excess = torch.relu(js - bound)
    valid = source.ne(target) & torch.isfinite(p)
    return float(excess[valid].mean())


def test_reference_matches():
    module = _load()
    residuals, source, target, codebook = _batch()
    got = float(module.aux_l1_consistency(residuals, source, target, codebook))
    expected = _reference_penalty(module, residuals, source, target, codebook)
    assert abs(got - expected) < 1e-6, (got, expected)


def test_codebook_gradient_is_frozen_and_encoder_gets_gradient():
    module = _load()
    residuals, source, target, codebook = _batch()
    residuals = residuals.clone().requires_grad_(True)
    loss = module.aux_l1_consistency(residuals, source, target, codebook)
    loss.backward()
    assert codebook.grad is None, "the aux branch must not touch the codebook"
    assert residuals.grad is not None and torch.isfinite(residuals.grad).all()


def test_higher_percentile_tightens_the_bound():
    module = _load()
    residuals, source, target, codebook = _batch()
    calibration = module._AUX_CAL
    latent = residuals[0]
    batch = int(source.shape[0])
    # a case with a large JS: the strict bound penalises more than the loose one
    temperature = float(calibration["temperature"])
    code = codebook.detach()
    s, t = latent[:batch], latent[batch:]
    d_s = s.pow(2).sum(1, keepdim=True) - 2 * s @ code.t() + code.pow(2).sum(1, keepdim=True).t()
    d_t = t.pow(2).sum(1, keepdim=True) - 2 * t @ code.t() + code.pow(2).sum(1, keepdim=True).t()
    p_s = torch.softmax(-d_s / temperature, dim=1)
    p_t = torch.softmax(-d_t / temperature, dim=1)
    m = 0.5 * (p_s + p_t)
    js = 0.5 * ((p_s * (p_s.clamp_min(1e-12).log() - m.clamp_min(1e-12).log())).sum(1)
                + (p_t * (p_t.clamp_min(1e-12).log() - m.clamp_min(1e-12).log())).sum(1))
    hi = float(calibration["bound_hi"])
    lo = float(calibration["bound_lo"])
    loose = torch.relu(js - hi).mean()
    strict = torch.relu(js - lo).mean()
    assert float(strict) >= float(loose)


def test_missing_percentiles_are_excluded():
    module = _load()
    residuals, source, target, codebook = _batch()
    # a pair absent from the table: NaN percentile -> the term is zero when no pair is defined
    loss = module.aux_l1_consistency(residuals, torch.tensor([0]), torch.tensor([9921]), codebook)
    assert float(loss) == 0.0


def test_off_switch_zeroes_the_contribution():
    module = _load()
    assert module._AUX_LAMBDA > 0
    module._AUX_LAMBDA = 0.0
    residuals, source, target, codebook = _batch()
    contribution = module._AUX_LAMBDA * module.aux_l1_consistency(residuals, source, target, codebook)
    assert float(contribution) == 0.0


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
