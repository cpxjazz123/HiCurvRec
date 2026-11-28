from pathlib import Path
p = Path('train_rqvae.py'); s = p.read_text()
s = s.replace('ARM_NAME = "TIGER_r48c100a_rq"', 'ARM_NAME = "TIGER_r48c100n10_rq"')
s = s.replace('ARM_VARIANT = "R48C100A"', 'ARM_VARIANT = "R48C100N10"')
s = s.replace("""POSITIVE_CURVATURE_RATIO = 1.0""",
"""POSITIVE_CURVATURE_RATIO = 1.0
# Issue #290 phase 2 (C10): the curvature-guided negative selection. The in-batch contrast's
# candidate set is fixed by the pairs, so the negatives are selected through the *mask*: for every
# source, the candidates that are its graph neighbours AND whose pair curvature lies in the
# pre-registered top fraction of that row are the predicted positives (false negatives) and are
# removed from its softmax. The loss formula and the tensor contract are unchanged.
NEGATIVE_MASK_RATIO = 0.10""")
s = s.replace("""def behavior_contrastive_loss(
    residuals: torch.Tensor,
    source_ids: torch.Tensor,
    target_ids: torch.Tensor,
) -> torch.Tensor:""",
"""def behavior_contrastive_loss(
    residuals: torch.Tensor,
    source_ids: torch.Tensor,
    target_ids: torch.Tensor,
    extra_mask: torch.Tensor | None = None,
) -> torch.Tensor:""")
s = s.replace("""        duplicate_targets = target_ids[:, None].eq(target_ids[None, :])
        duplicate_targets.fill_diagonal_(False)""",
"""        duplicate_targets = target_ids[:, None].eq(target_ids[None, :])
        duplicate_targets.fill_diagonal_(False)
        if extra_mask is not None:
            # Issue #290 phase 2: the curvature-predicted positives are not negatives.
            duplicate_targets = duplicate_targets | extra_mask""")
s = s.replace("""def _curvature_candidate_mask""", """def _curvature_candidate_mask""")
s = s.replace("""def _tokenizer_config() -> SimpleNamespace:""",
'''def _curvature_candidate_mask(index, source_ids: torch.Tensor, target_ids: torch.Tensor,
                              ratio: float) -> torch.Tensor:
    """Issue #290 phase 2: the [B,B] mask of source-candidate pairs that are predicted positives.

    A candidate is eligible when it is a visible-graph neighbour of the source with a defined pair
    curvature; within each row the top ``ratio`` fraction of the eligible curvatures is masked (the
    false-negative protection, ``排除已知正样本``). The curvature is read from the sampling artifact
    and never enters the loss value itself.
    """
    import numpy as np
    src = source_ids.detach().cpu().numpy().astype(np.int64)
    tgt = target_ids.detach().cpu().numpy().astype(np.int64)
    lo = np.minimum(src[:, None], tgt[None, :])
    hi = np.maximum(src[:, None], tgt[None, :])
    keys = lo * 24587 + hi
    pos = np.searchsorted(index.key, keys.ravel())
    pos = np.clip(pos, 0, len(index.key) - 1)
    found = index.key[pos] == keys.ravel()
    curv = np.full(keys.size, np.nan, dtype=np.float64)
    curv[found] = index.mean_curvature[pos[found]]
    curv = curv.reshape(keys.shape)
    adjacent = index.undirected[src][:, tgt]
    adjacent = np.asarray(adjacent.todense(), dtype=bool)
    eligible = adjacent & np.isfinite(curv) & (src[:, None] != tgt[None, :])
    mask = np.zeros(keys.shape, dtype=bool)
    for row in range(keys.shape[0]):
        cols = np.flatnonzero(eligible[row])
        if cols.size == 0:
            continue
        k = max(1, int(round(ratio * cols.size)))
        chosen = cols[np.argsort(-curv[row, cols], kind='stable')[:k]]
        mask[row, chosen] = True
    return torch.from_numpy(mask)


def _tokenizer_config() -> SimpleNamespace:''')
s = s.replace("""            behavior_loss = behavior_contrastive_loss(
                residuals, source_ids, target_ids
            )""",
"""            candidate_mask = _curvature_candidate_mask(
                pair_index, source_ids, target_ids, NEGATIVE_MASK_RATIO)
            behavior_loss = behavior_contrastive_loss(
                residuals, source_ids, target_ids, candidate_mask.to(device)
            )""")
s = s.replace("""    pair_dataset, pair_manifest = curvature_guided_pairs(
        train_frame, POSITIVE_CURVATURE_RATIO,
        cache_dir=REPO_ROOT / "results" / "research" / "issue290" / "selection_cache")""",
"""    pair_dataset, pair_manifest = curvature_guided_pairs(
        train_frame, POSITIVE_CURVATURE_RATIO,
        cache_dir=REPO_ROOT / "results" / "research" / "issue290" / "selection_cache")
    pair_index_for_mask = None
    from curvature_pairs import CurvatureIndex as _CI
    pair_index_for_mask = _CI(REPO_ROOT)""")
s = s.replace("""                pair_index, source_ids, target_ids, NEGATIVE_MASK_RATIO)""",
"""                pair_index_for_mask, source_ids, target_ids, NEGATIVE_MASK_RATIO)""")
p.write_text(s)
print('phase2 patched')
