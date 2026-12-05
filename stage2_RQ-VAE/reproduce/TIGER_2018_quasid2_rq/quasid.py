"""Issue #419: QuaSID (paper arxiv 2603.00632 section 4) inside the RQ-VAE.

- Collaborative dual-tower contrastive alignment on Swing-style trigger/target pairs from the
  frozen training split (normalized encoder embeddings, scaled batch similarities, diagonal
  positives).  The InfoNCE denominator masks same-trigger false negatives exactly as the
  paper's M_{m,n}: column n is excluded for row m when n != m and the two pairs share the
  trigger item id.
- CVPM: the valid-pair mask M masks the same item and the constructed positive pairs.
- HaMR: mask-conditioned hinge margins on the cosine distance, partitioned by the SID Hamming
  distance: full collisions (H=0) and partial collisions (0<H<=R).

The margins are the paper's offline setup (Appendix A.2: R=1, m_full=0.8,
m_partial=0.5) and the weights are the public Amazon-Beauty reference in
section 5.6 (lambda_full=0.2, lambda_partial=0.1); the loss structure follows
equations (6)-(12) of the paper.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

TEMPERATURE = 0.1
LAMBDA_CL = 0.1
LAMBDA_FULL = 0.2
LAMBDA_PARTIAL = 0.1
MARGIN_FULL = 0.8
MARGIN_PARTIAL = 0.5
# Eq. (13) divides each group by |Omega| + epsilon and leaves the value open;
# 1e-6 is the project's small stability constant.  The count is cast to the
# distance dtype so the denominator stays in the numerator's precision.
HAMR_EPSILON = 1e-6
HAMMING_RADIUS = 1
PAIR_BATCH = 2048


SWING_ALPHA = 1.0


def _interaction_sets(train_frame) -> dict[int, set[int]]:
    """Every training item a user touched, deduplicated across that user's prefixes.

    The frozen train split repeats each user across growing prefixes; the union of
    ``history``, ``seen_history`` and ``target`` per ``user`` is the user's item
    set, so a repeated prefix cannot create a second relation.
    """
    users: dict[int, set[int]] = {}
    for user, history, seen, target in zip(
            train_frame["user"].to_numpy(), train_frame["history"].to_numpy(),
            train_frame["seen_history"].to_numpy(), train_frame["target"].to_numpy()):
        items = users.setdefault(int(user), set())
        if history is not None:
            items.update(int(x) for x in history)
        if seen is not None:
            items.update(int(x) for x in seen)
        items.add(int(target))
    return users


def swing_scores(train_frame, alpha: float = SWING_ALPHA) -> list[tuple[float, int, int]]:
    """Swing Eq. (2) over the real users of the frozen training split.

    ``s(i,j) = sum_{u,v in U_i & U_j, u<v} w_u w_v / (alpha + |I_u & I_v|)`` with
    ``w_u = 1/sqrt(|I_u|)``.  Only unordered user pairs are summed, matching the
    paper's worked example (``[A,B]`` contributes once).  Positive support (at
    least two common users) is the minimal auditable threshold: the industrial
    cleaning thresholds are not published.  Pairs are ranked by descending score
    then ascending item ids; direction is the canonical ``i < j`` because Swing
    is symmetric.  Item ids are returned as ``(score, trigger, target)``.
    """
    users = _interaction_sets(train_frame)
    weights = {u: 1.0 / np.sqrt(len(items)) for u, items in users.items()}
    item_users: dict[int, set[int]] = {}
    for user, items in users.items():
        for item in items:
            item_users.setdefault(item, set()).add(user)
    counts: dict[tuple[int, int], int] = {}
    for items in users.values():
        ordered = sorted(items)
        for a in range(len(ordered)):
            for b in range(a + 1, len(ordered)):
                key = (ordered[a], ordered[b])
                counts[key] = counts.get(key, 0) + 1
    scored: list[tuple[float, int, int]] = []
    for (i, j), support in counts.items():
        if support < 2:
            continue
        common = sorted(item_users[i] & item_users[j])
        if len(common) < 2:
            continue
        score = 0.0
        for a, u in enumerate(common):
            wu = weights[u]
            iu = users[u]
            for v in common[a + 1:]:
                score += wu * weights[v] / (alpha + len(iu & users[v]))
        if score > 0.0:
            scored.append((score, int(i), int(j)))
    scored.sort(key=lambda item: (-item[0], item[1], item[2]))
    return scored


def swing_pairs(train_frame) -> np.ndarray:
    """Ranked Swing (trigger, target) pairs for the dual tower and CVPM."""
    scores = swing_scores(train_frame)
    if not scores:
        return np.empty((0, 2), dtype=np.int64)
    return np.asarray([(i, j) for _, i, j in scores], dtype=np.int64)


def dual_tower_loss(z: torch.Tensor, trigger: torch.Tensor, target: torch.Tensor,
                    trigger_ids: torch.Tensor | None = None) -> torch.Tensor:
    e = F.normalize(z, dim=-1)
    sim = e[trigger] @ e[target].t() / TEMPERATURE
    labels = torch.arange(sim.shape[0], device=sim.device)
    if trigger_ids is not None:
        # Paper L_cl: M_{m,n}=0 for n != m when id(e_t^n)=id(e_t^m), i.e. a
        # repeated trigger item is a false negative for every other column.
        same = trigger_ids[:, None].eq(trigger_ids[None, :])
        same = same & ~torch.eye(same.shape[0], dtype=torch.bool, device=same.device)
        sim = sim.masked_fill(same, float("-inf"))
    return F.cross_entropy(sim, labels)


def cvpm_mask(item_ids: torch.Tensor, positive_pairs: torch.Tensor) -> torch.Tensor:
    """Mask the same item's every position and the constructed (bidirectional) positives."""
    n = item_ids.numel()
    mask = torch.ones(n, n, device=item_ids.device)
    mask.fill_diagonal_(0.0)
    same = item_ids.unsqueeze(0) == item_ids.unsqueeze(1)
    mask[same] = 0.0
    rows = positive_pairs[:, 0]
    cols = positive_pairs[:, 1]
    mask[rows, cols] = 0.0
    mask[cols, rows] = 0.0
    return mask


def hamr_loss(z: torch.Tensor, sids: torch.Tensor, item_ids: torch.Tensor,
              positive_pairs: torch.Tensor) -> torch.Tensor:
    e = F.normalize(z, dim=-1)
    dist = 1.0 - e @ e.t()
    hamming = (sids.unsqueeze(0) != sids.unsqueeze(1)).sum(-1).float()
    mask = cvpm_mask(item_ids, positive_pairs)
    full = ((hamming == 0) & (mask > 0)).float()
    partial = ((hamming > 0) & (hamming <= HAMMING_RADIUS) & (mask > 0)).float()
    # Eq. (13): every qualified pair, including a zero-hinge pair, counts; an
    # empty group has numerator 0 and therefore contributes exactly zero.
    full_count = full.sum().to(dist.dtype) + HAMR_EPSILON
    partial_count = partial.sum().to(dist.dtype) + HAMR_EPSILON
    loss_full = (full * F.relu(MARGIN_FULL - dist)).sum() / full_count
    loss_partial = (partial * F.relu(MARGIN_PARTIAL - dist)).sum() / partial_count
    return LAMBDA_FULL * loss_full + LAMBDA_PARTIAL * loss_partial
