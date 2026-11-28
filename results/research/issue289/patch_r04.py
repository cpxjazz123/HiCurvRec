from pathlib import Path

# ---- the loss module: the weighted mean + the bucket populations
p = Path('pair_rank_loss.py'); s = p.read_text()
s = s.replace("""def pair_ranking_loss(q: torch.Tensor, pos_b, pos_c, neg_d, neg_e, margin: float = MARGIN) -> torch.Tensor:
    \"\"\"``mean over the groups of max(0, d_pos - d_neg + margin)``.\"\"\"
    if not (margin > 0):
        raise ValueError("the margin must be positive")
    d_pos, d_neg = pair_distances(q, pos_b, pos_c, neg_d, neg_e)
    if d_pos.numel() == 0:
        return q.sum() * 0.0
    return torch.relu(d_pos - d_neg + float(margin)).mean()""",
"""def pair_ranking_loss(q: torch.Tensor, pos_b, pos_c, neg_d, neg_e, margin: float = MARGIN,
                      weight=None) -> torch.Tensor:
    \"\"\"``mean over the groups of max(0, d_pos - d_neg + margin)``.

    Issue #289 R04: with ``weight`` the mean is group-weighted (``sum(w*hinge)/sum(w)``), so the
    hinge on the groups whose negative pair lives in a large L1 bucket can carry more of the loss.
    \"\"\"
    if not (margin > 0):
        raise ValueError("the margin must be positive")
    d_pos, d_neg = pair_distances(q, pos_b, pos_c, neg_d, neg_e)
    if d_pos.numel() == 0:
        return q.sum() * 0.0
    hinge = torch.relu(d_pos - d_neg + float(margin))
    if weight is None:
        return hinge.mean()
    w = torch.as_tensor(weight, device=q.device, dtype=q.dtype)
    if w.numel() != hinge.numel():
        raise ValueError("one weight per group is required")
    if not bool(torch.all(w > 0)):
        raise ValueError("the group weights must be positive")
    return (hinge * w).sum() / w.sum()


def bucket_sizes(tokens, level: int = LEVEL) -> "np.ndarray":
    \"\"\"Issue #289 R04: the L1 bucket population of every item.

    ``tokens`` is ``[items, levels]`` of the selected code indices; the result is, per item, the
    number of items that share its L1 code — the population the validation N counts.
    \"\"\"
    codes = np.asarray(tokens)[:, int(level)].astype(np.int64)
    if codes.ndim != 1 or codes.size == 0:
        raise ValueError("one code column is required")
    if codes.min() < 0:
        raise ValueError("code indices must be non-negative")
    counts = np.bincount(codes)
    return counts[codes].astype(np.float64)""")
p.write_text(s)

# ---- the trainer: the catalogue bucket populations, refreshed, and the weighted hinge
t = Path('train_rqvae.py'); u = t.read_text()
u = u.replace("""from pair_rank_loss import (LEVEL, PairIndex, hard_level_embedding, pair_ranking_diagnostics,
                            pair_ranking_loss, scaled_ste_q)""",
"""from pair_rank_loss import (LEVEL, PairIndex, bucket_sizes, hard_level_embedding,
                            pair_ranking_diagnostics, pair_ranking_loss, scaled_ste_q)""")
u = u.replace("""PAIR_BUDGET_CODEBOOK = 0.10
PAIR_BUDGET_ENCODER  = 0.02""",
"""PAIR_BUDGET_CODEBOOK = 0.10
PAIR_BUDGET_ENCODER  = 0.02
# Issue #289 R04: the bucket weights track the partition they target, so they are recomputed
# from the current codes every 100 epochs (the same constant at every refresh).
BUCKET_REFRESH_EPOCHS = 100""")
u = u.replace("""def _pair_terms(raw_module, catalogue, index, rng, groups, beta_c=1.0, beta_e=1.0):""",
"""def _catalogue_bucket_sizes(raw_module, catalogue):
    \"\"\"Issue #289 R04: the current L1 bucket population of every catalogue item.\"\"\"
    with torch.no_grad():
        for layer in raw_module.rq.vq_layers:
            layer._skip_ddp_reduce = True
        try:
            tokens = raw_module.get_indices(catalogue)
        finally:
            for layer in raw_module.rq.vq_layers:
                layer._skip_ddp_reduce = False
    return bucket_sizes(tokens.detach().cpu().numpy())


def _pair_terms(raw_module, catalogue, index, rng, groups, beta_c=1.0, beta_e=1.0, bucket=None):""")
u = u.replace("""    q = scaled_ste_q(c1, z, beta_c, beta_e)
    return pair_ranking_loss(q, *rows, PAIR_MARGIN), q, rows""",
"""    q = scaled_ste_q(c1, z, beta_c, beta_e)
    weight = None
    if bucket is not None:
        weight = 0.5 * (bucket[index.neg_d[selected]] + bucket[index.neg_e[selected]])
    return pair_ranking_loss(q, *rows, PAIR_MARGIN, weight), q, rows""")
u = u.replace("""            pair_loss, pair_q, pair_rows = _pair_terms(
                raw_module, pair_catalogue, pair_index, pair_rng, PAIR_GROUPS, beta_c, beta_e)""",
"""            if epoch == 1 or (epoch - 1) % BUCKET_REFRESH_EPOCHS == 0:
                item_bucket = _catalogue_bucket_sizes(raw_module, pair_catalogue)
            pair_loss, pair_q, pair_rows = _pair_terms(
                raw_module, pair_catalogue, pair_index, pair_rng, PAIR_GROUPS, beta_c, beta_e,
                item_bucket)""")
t.write_text(u)
print('patched')
