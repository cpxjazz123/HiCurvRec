"""Independent per-row reference for the Issue #1147 centered-Borda rerank."""
from __future__ import annotations


def centered_borda(items, real_mask, prior):
    """prior: list of float|None, one per slot. None = no reciprocal edge/neutral."""
    edge = [i for i, (ok, value) in enumerate(zip(real_mask, prior)) if ok and value is not None]
    out = [0.0] * len(items)
    m = len(edge)
    if not m:
        return out
    order = sorted(edge, key=lambda i: (-float(prior[i]), int(items[i])))
    for rank, i in enumerate(order):
        out[i] = rank - (m - 1) / 2.0
    return out


def order_row(items, retrieval_rank, real_mask, prior):
    items = [int(x) for x in items]
    ranks = [int(x) for x in retrieval_rank]
    real = [bool(x) for x in real_mask]
    borda = centered_borda(items, real, prior)
    final = []
    for i in range(len(items)):
        if real[i]:
            final.append(float(ranks[i]) + borda[i])
        else:
            final.append(1e6 + ranks[i])
    order = sorted(range(len(items)), key=lambda i: (final[i], ranks[i], items[i]))
    return [items[i] for i in order], borda
