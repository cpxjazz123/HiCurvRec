"""Issue #1070: L3-only codebook-usage regularizer with a stop-gradient.

The v28/v29 post-hoc L3 remaps failed: changing hard SID tokens after training
perturbs the joint beam without improving full recall.  v30 instead adds a
training-time usage entropy term for the **third** codebook only.  Its input is
detached, so no gradient can reach the encoder, the L2 residual, or the L1/L2
codebooks; only the L3 code embedding receives the usage gradient.

strength=0 returns an exact zero tensor and leaves the v26 objective bitwise.
"""
from __future__ import annotations

import math
from collections import Counter

import torch
import torch.nn.functional as F

SCHEMA = "genrec.issue1070.v30_l3usage/1"
RULE_ID = "training.v30.stopgrad_l3_usage_entropy"
DEFAULT_STRENGTH = 0.1
DEFAULT_TEMPERATURE = 0.1


class Capture:
    """Capture the residual entering the L3 quantizer, detached."""

    def __init__(self, layer):
        self.layer = layer
        self.last = None
        self._handle = layer.register_forward_pre_hook(self._hook)

    def _hook(self, _module, args):
        if args and torch.is_tensor(args[0]):
            self.last = args[0].detach()
        return None

    def close(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


def usage_loss(z, layer, *, strength: float = DEFAULT_STRENGTH,
               temperature: float = DEFAULT_TEMPERATURE) -> torch.Tensor:
    """KL(uniform || soft L3 usage), with z detached so gradients stop at L3."""
    if strength < 0:
        raise ValueError("strength must be non-negative")
    if strength == 0.0:
        return torch.zeros((), device=z.device, dtype=z.dtype)
    z = z.detach()
    codebook = layer.get_code_embs()
    if not torch.is_tensor(codebook) or not codebook.requires_grad:
        return torch.zeros((), device=z.device, dtype=z.dtype)
    distances = (
        z.pow(2).sum(1, keepdim=True)
        - 2.0 * z @ codebook.t()
        + codebook.pow(2).sum(1, keepdim=True).t()
    )
    probs = F.softmax(-distances / float(temperature), dim=-1)
    usage = probs.mean(dim=0)
    # KL(uniform || usage) plus a max-bucket gap: both are zero at uniform
    # usage, positive for concentration, and differentiable w.r.t. the L3 codes.
    entropy_gap = (usage * torch.log(usage * usage.numel() + 1e-12)).sum()
    max_gap = (usage.max() - 1.0 / usage.numel()).pow(2)
    return float(strength) * (entropy_gap + max_gap)


def usage_stats(tokens, codebook_size: int = 256) -> dict:
    """Hard-token usage diagnostics for the exported SID."""
    import numpy as np

    arr = np.asarray(tokens, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError("tokens must be [items, >=3]")
    l3 = arr[:, 2]
    counts = np.bincount(l3, minlength=int(codebook_size))
    probs = counts[counts > 0] / float(len(l3))
    entropy = float(-(probs * np.log(probs)).sum()) if len(probs) else 0.0
    trigrams = Counter(tuple(int(v) for v in row[:3]) for row in arr)
    return {
        "schema": SCHEMA,
        "rule_id": RULE_ID,
        "items": int(len(l3)),
        "l3_unique": int((counts > 0).sum()),
        "l3_max_bucket": int(counts.max()) if len(counts) else 0,
        "l3_entropy": entropy,
        "l3_entropy_normalized": float(entropy / math.log(int(codebook_size))) if codebook_size > 1 else 0.0,
        "distinct_trigrams": int(len(trigrams)),
        "trigram_collision": float(1.0 - len(trigrams) / len(arr)) if len(arr) else 0.0,
    }
