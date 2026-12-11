"""Mechanism-specific deterministic random hooks (Issue #983).

Every hook receives ``(seed, epoch, step)`` and returns a private generator;
never read the process-global RNG for a mechanism draw.
"""
from __future__ import annotations

import torch

HOOKS = {
    "PAT": [],
    "CARD": ["dead_code_revival"],
    "SimCIT": ["gumbel_noise"],
    "GrIS": ["anchor_sampling", "periodic_refit"],
    "FlexCode": ["router_tie_break", "bucket_boundary"],
    "PRQ": ["kmeans"],
    "LAMIA": ["kmeans"],
    "QINCo": ["initialization"],
    "HG-Rec": ["hyperbolic_operators"],
}


def rng_for(seed: int, epoch: int, step: int) -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed((int(seed) * 1_000_003 + int(epoch) * 1009 + int(step)) % (2 ** 63 - 1))
    return generator


def registered(arm: str) -> list[str]:
    return list(HOOKS.get(arm, []))
