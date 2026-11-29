"""Issue #291: mutation tests for the weighted positive loss.

Each mutant is a copy of the production ``behavior_contrastive_loss`` body with exactly one
deliberate change, executed on the same pinned distance batch as the known-answer tests; the
designated hand-computed expectation must catch every one.
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[4]
WT = REPO / "stage2_RQ-VAE" / "TIGER_2018_kwt_rq" / "train_rqvae.py"
FIXED = torch.tensor([[1.0, 1.05], [1.02, 1.0]])


def _load():
    tree = str(WT.parent)
    if tree not in sys.path:
        sys.path.insert(0, tree)
    spec = importlib.util.spec_from_file_location("k291_wt_train_mut", WT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["k291_wt_train_mut"] = module
    spec.loader.exec_module(module)
    from model import r48k_geometry as geometry
    geometry.behaviour_distances = lambda source, candidates, k_s, k_t: FIXED
    return module


def _hand(module, weights):
    """The designated expectation: closed-form CE rows with the specified weighting."""
    t = module.BEHAVIOR_TEMPERATURE
    ce0 = math.log(1 + math.exp(-0.05 / t))
    ce1 = math.log(1 + math.exp(-0.02 / t))
    w = list(weights)
    fallback = [math.isnan(x) for x in w]
    w = [1.0 if f else x for x, f in zip(w, fallback)]
    defined = [x for x, f in zip(w, fallback) if not f]
    if defined:
        scale = 1.0 / (sum(defined) / len(defined))
        w = [x if f else x * scale for x, f in zip(w, fallback)]
    return (w[0] * ce0 + w[1] * ce1) / 2.0


def _batch():
    residuals = torch.zeros(1, 4, 2)
    sources = torch.tensor([0, 2]); targets = torch.tensor([1, 0])
    return residuals, sources, targets


def _production(module, weights):
    residuals, sources, targets = _batch()
    return float(module.behavior_contrastive_loss(
        residuals, sources, targets,
        pair_weights=torch.tensor(weights, dtype=torch.float32)))


def _ce_terms(module):
    t = module.BEHAVIOR_TEMPERATURE
    logits = -FIXED / t
    return F.cross_entropy(logits, torch.tensor([0, 1]), reduction="none")


def _mutant_nan_raw(module, weights):
    """M1: the fallback NaN is used raw (no replacement by 1)."""
    terms = _ce_terms(module)
    w = torch.tensor(weights, dtype=torch.float32)
    return float((terms * w).mean())


def _mutant_no_normalisation(module, weights):
    """M2: the defined weights are not renormalised to batch-mean 1."""
    terms = _ce_terms(module)
    return float((terms * torch.tensor(weights, dtype=torch.float32)).mean())


def _mutant_fallback_in_mean(module, weights):
    """M3: the normalisation mean includes the fallback rows."""
    terms = _ce_terms(module)
    w = torch.tensor([1.0 if math.isnan(x) else x for x in weights], dtype=torch.float32)
    w = w / w.mean()
    return float((terms * w).mean())


def _mutant_weights_on_negatives(module, weights):
    """M4: the weight is added to the row's other logit instead of scaling the positive term."""
    t = module.BEHAVIOR_TEMPERATURE
    logits = (-FIXED / t).clone()
    logits[0, 1] += weights[0]
    logits[1, 0] += weights[1]
    ce = torch.logsumexp(logits, dim=1) - torch.diag(logits)
    return float(ce.mean())


def _mutant_double_application(module, weights):
    """M5: the weights are applied twice."""
    terms = _ce_terms(module)
    w = torch.tensor(weights, dtype=torch.float32)
    w = w / w.mean()
    return float(((terms * w) * w).mean())


CASES = [
    ("M1_nan_fallback_raw", [float("nan"), 1.5], _mutant_nan_raw),
    ("M2_no_normalisation", [1.5, 1.5], _mutant_no_normalisation),
    ("M3_fallback_in_mean", [float("nan"), 1.5], _mutant_fallback_in_mean),
    ("M4_weights_on_negatives", [1.25, 0.75], _mutant_weights_on_negatives),
    ("M5_double_application", [1.25, 0.75], _mutant_double_application),
]


def test_hand_expectation_matches_the_production_path():
    module = _load()
    for weights in ([1.25, 0.75], [float("nan"), 1.5], [1.0, 1.0]):
        got = _production(module, weights)
        expected = _hand(module, weights)
        assert abs(got - expected) < 1e-6, (weights, got, expected)


def test_every_mutation_is_caught():
    module = _load()
    caught = []
    for name, weights, mutant in CASES:
        expected = _hand(module, weights)
        got = mutant(module, weights)
        differs = got != got or abs(got - expected) > 1e-6  # NaN or a real deviation
        assert differs, f"{name} not caught: expected {expected}, mutated {got}"
        caught.append(name)
    assert len(caught) == 5, caught
    print("caught:", caught)


if __name__ == "__main__":
    test_hand_expectation_matches_the_production_path()
    test_every_mutation_is_caught()
    print("PASS mutation suite")
