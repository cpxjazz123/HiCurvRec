"""Independent pure-Python reference for the issue #369 diffusion target and coarse-code KL.

No numpy, no torch, no import of the production module. Diffusion weights are exact
``fractions.Fraction`` values; the production path accumulates float64. The two paths
therefore differ in arithmetic and in loop shape (exact rational path enumeration vs
float accumulation), not only in transcription.
"""
from __future__ import annotations

from fractions import Fraction
import math


def transition_edges(sequences, n_items):
    counts = {}
    for sequence in sequences:
        values = [int(value) for value in sequence]
        for left, right in zip(values[:-1], values[1:]):
            if not (0 <= left < n_items and 0 <= right < n_items):
                raise ValueError("item id outside the item table")
            if left == right:
                continue
            key = (min(left, right), max(left, right))
            counts[key] = counts.get(key, 0) + 1
    return [(left, right, counts[(left, right)]) for left, right in sorted(counts)]


def diffusion_targets(sequences, n_items, top_k=32, second=Fraction(1, 2)):
    edges = transition_edges(sequences, n_items)
    links = [dict() for _ in range(n_items)]
    for left, right, weight in edges:
        links[left][right] = weight
        links[right][left] = weight
    degree = [sum(row.values()) for row in links]
    targets = {}
    for anchor in range(n_items):
        if degree[anchor] <= 0:
            continue
        p_row = {item: Fraction(weight, degree[anchor]) for item, weight in links[anchor].items()}
        score = dict(p_row)
        for middle, p_weight in p_row.items():
            for item, raw in links[middle].items():
                contribution = second * p_weight * Fraction(raw, degree[middle])
                score[item] = score.get(item, Fraction(0)) + contribution
        score.pop(anchor, None)
        ranked = [(item, weight) for item, weight in score.items() if weight > 0]
        ranked.sort(key=lambda pair: (-pair[1], pair[0]))
        ranked = ranked[:top_k]
        total = sum(weight for _, weight in ranked)
        if not ranked or total <= 0:
            continue
        targets[anchor] = [(item, float(weight / total)) for item, weight in ranked]
    return targets


def soft_assignment(codebook, latent, temperature=0.2):
    values = []
    for centre in codebook:
        distance = sum((a - b) ** 2 for a, b in zip(latent, centre))
        values.append(-distance / temperature)
    top = max(values)
    weights = [math.exp(value - top) for value in values]
    total = sum(weights)
    return [weight / total for weight in weights]


def kl_divergence(target, model):
    total = 0.0
    for p, q in zip(target, model):
        if p <= 0:
            continue
        total += p * (math.log(p) - math.log(q))
    return total
