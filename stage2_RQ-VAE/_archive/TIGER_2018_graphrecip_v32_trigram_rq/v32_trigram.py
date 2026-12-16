"""Issue #1073: full-SID trigram discriminability regularizer.

The regularizer works on the first three SID tokens.  It groups the batch by the
detached (L1,L2) prefix, computes a soft L3 assignment for each item, and
penalises the within-prefix collision probability plus max-bucket concentration.
Only the L3 code embedding receives gradients; the encoder and L1/L2 are
detached.  strength=0 is an exact zero and leaves the v26 objective unchanged.
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

SCHEMA = "genrec.issue1073.v32_trigram/1"
RULE_ID = "training.v32.stopgrad_full_sid_trigram_discriminability"
DEFAULT_STRENGTH = 0.1
DEFAULT_TEMPERATURE = 0.03


class Capture:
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


def soft_trigram_loss(z, prefix_tokens, layer, *, strength: float = DEFAULT_STRENGTH,
                      temperature: float = DEFAULT_TEMPERATURE) -> torch.Tensor:
    """Penalise within-(L1,L2) soft L3 collision; z and prefixes are detached."""
    if strength < 0:
        raise ValueError("strength must be non-negative")
    if strength == 0.0:
        return torch.zeros((), device=z.device, dtype=z.dtype)
    z = z.detach()
    prefix = prefix_tokens.detach().to(device=z.device).long()
    if prefix.ndim != 2 or prefix.shape[1] < 2:
        raise ValueError("prefix_tokens must be [batch, >=2]")
    prefix = prefix[:, :2]
    codebook = layer.get_code_embs()
    if not torch.is_tensor(codebook) or not codebook.requires_grad:
        return torch.zeros((), device=z.device, dtype=z.dtype)
    distances = (
        z.pow(2).sum(1, keepdim=True)
        - 2.0 * z @ codebook.t()
        + codebook.pow(2).sum(1, keepdim=True).t()
    )
    probs = F.softmax(-distances / float(temperature), dim=-1)
    unique, inverse = torch.unique(prefix, dim=0, return_inverse=True)
    bucket_count = unique.shape[0]
    k = probs.shape[1]
    sums = torch.zeros(bucket_count, k, device=z.device, dtype=probs.dtype)
    sums.index_add_(0, inverse, probs)
    counts = torch.bincount(inverse, minlength=bucket_count).to(probs.dtype).unsqueeze(1)
    usage = sums / counts.clamp_min(1.0)
    collision = (usage.pow(2).sum(dim=1)).mean() - 1.0 / k
    max_gap = (usage.max(dim=1).values - 1.0 / k).pow(2).mean()
    return float(strength) * (collision + max_gap)


def trigram_stats(tokens, codebook_size: int = 256) -> dict:
    arr = np.asarray(tokens, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError("tokens must be [items, >=3]")
    tri = [tuple(int(v) for v in row[:3]) for row in arr]
    counts = Counter(tri)
    prefix = Counter(tuple(int(v) for v in row[:2]) for row in arr)
    l3 = Counter(int(row[2]) for row in arr)
    probs = np.asarray(list(counts.values()), dtype=np.float64) / len(arr)
    entropy = float(-(probs * np.log(probs)).sum()) if len(probs) else 0.0
    return {
        "schema": SCHEMA, "rule_id": RULE_ID, "items": int(len(arr)),
        "distinct_trigrams": int(len(counts)),
        "trigram_coverage": float(len(counts) / len(arr)) if arr.size else 0.0,
        "trigram_entropy": entropy,
        "trigram_entropy_normalized": float(entropy / math.log(len(arr))) if len(arr) > 1 else 0.0,
        "trigram_collision": float(1.0 - len(counts) / len(arr)) if arr.size else 0.0,
        "max_trigram_bucket": int(max(counts.values())) if counts else 0,
        "prefixes": int(len(prefix)),
        "max_prefix_bucket": int(max(prefix.values())) if prefix else 0,
        "l3_unique": int(len(l3)),
        "l3_max_bucket": int(max(l3.values())) if l3 else 0,
    }
