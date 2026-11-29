"""GPU item mapping and top-k selection for the Stage3 evaluation.

Replaces the per-user Python loop (dict lookups, sets, list scans) with tensor work:

* the SID tuple -> item table is one sorted int64 key tensor + ``searchsorted``;
* duplicate and seen-history filtering is a boolean [batch, n_items] mask;
* the beam-order scan is 20 vectorised steps (one per beam slot), plus a vectorised
  fallback scan -- the same order and the same rules as the reference loop.

``select_items_reference`` keeps the original loop verbatim so tests can prove the two
produce identical selections and ranks.
"""
from __future__ import annotations

import torch


def build_code_tables(code_to_item: dict, max_token: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Sorted integer keys ``t1*V^2 + t2*V + t3`` and their item ids on ``device``."""
    vocab = int(max_token) + 1
    entries = sorted(code_to_item.items())
    keys = []
    items = []
    for code, item in entries:
        key = 0
        for token in code:
            key = key * vocab + int(token)
        keys.append(key)
        items.append(int(item))
    return (torch.tensor(keys, dtype=torch.long, device=device),
            torch.tensor(items, dtype=torch.long, device=device))


def fold_codes(sid_tokens: torch.Tensor, max_token: int) -> torch.Tensor:
    """[..., d] token tuples -> int64 keys with the same folding as build_code_tables."""
    vocab = int(max_token) + 1
    keys = torch.zeros(sid_tokens.shape[:-1], dtype=torch.long, device=sid_tokens.device)
    for level in range(sid_tokens.shape[-1]):
        keys = keys * vocab + sid_tokens[..., level]
    return keys


@torch.no_grad()
def select_items(
    sid_tokens: torch.Tensor,          # [batch, beam, d] on GPU
    keys: torch.Tensor,                # sorted code keys
    items: torch.Tensor,               # item id per key
    n_items: int,
    max_k: int,
    seen_items: torch.Tensor | None = None,   # [batch, L] item ids (padding ignored by mask)
    seen_mask: torch.Tensor | None = None,    # [batch, L] bool
    fallback: torch.Tensor | None = None,     # [F] item ids in fallback order
    max_token: int = 10_000,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(selected [batch, max_k], from_fallback [batch, max_k])``.

    Semantics identical to ``select_items_reference``: beam order, drop invalid codes,
    drop duplicates and seen history, then fill from the ordered fallback list.
    """
    device = sid_tokens.device
    batch = int(sid_tokens.shape[0])
    beam = int(sid_tokens.shape[1])

    batch_keys = fold_codes(sid_tokens, max_token).reshape(-1)
    pos = torch.searchsorted(keys, batch_keys).clamp_max(keys.numel() - 1)
    match = keys[pos] == batch_keys
    mapped = torch.where(match, items[pos], torch.full_like(pos, -1)).view(batch, beam)

    seen = torch.zeros((batch, n_items), dtype=torch.bool, device=device)
    if seen_items is not None and seen_mask is not None:
        ids = seen_items.long().clamp(0, n_items - 1)
        # logical OR per item: duplicates in the history are common and a plain scatter
        # would let a False duplicate overwrite a True one.
        seen = torch.zeros((batch, n_items), dtype=torch.long, device=device)
        seen.scatter_add_(1, ids, seen_mask.bool().to(device).long())
        seen = seen > 0

    selected = torch.full((batch, max_k), -1, dtype=torch.long, device=device)
    from_fallback = torch.zeros((batch, max_k), dtype=torch.bool, device=device)
    slot = torch.zeros(batch, dtype=torch.long, device=device)
    taken = torch.zeros((batch, n_items), dtype=torch.bool, device=device)
    rows = torch.arange(batch, device=device)

    def take(cand: torch.Tensor, fallback_path: torch.Tensor | None = None) -> None:
        ok = (cand >= 0) & (slot < max_k)
        safe = cand.clamp_min(0)
        ok &= ~seen.gather(1, safe.unsqueeze(1)).squeeze(1)
        ok &= ~taken.gather(1, safe.unsqueeze(1)).squeeze(1)
        if not bool(ok.any()):
            return
        idx = rows[ok]
        selected[idx, slot[idx]] = cand[ok]
        taken[idx, safe[ok]] = True
        if fallback_path is not None:
            from_fallback[idx, slot[idx]] = fallback_path[ok]
        slot[idx] += 1

    for beam_index in range(beam):
        take(mapped[:, beam_index])

    if fallback is not None:
        for step in range(int(fallback.numel())):
            if bool((slot >= max_k).all()):
                break
            cand = fallback[step].expand(batch)
            take(cand, torch.ones(batch, dtype=torch.bool, device=device))

    if bool((selected < 0).any()):
        raise RuntimeError("could not produce max_k item predictions for every eval row")
    return selected, from_fallback


def select_items_reference(
    sid_tokens_cpu,
    code_to_item: dict,
    seen_items,
    seen_mask,
    fallback_ids,
    max_k: int,
    exclude_history: bool,
) -> list[list[int]]:
    """The original per-row loop, kept as the parity oracle for select_items."""
    batch = int(sid_tokens_cpu.shape[0])
    beam = int(sid_tokens_cpu.shape[1])
    selected_rows = []
    for row_index in range(batch):
        excluded = set()
        if exclude_history and seen_items is not None and seen_mask is not None:
            excluded = {
                int(item_id)
                for item_id, keep in zip(
                    seen_items[row_index].tolist(), seen_mask[row_index].tolist())
                if keep
            }
        selected = []
        selected_set = set()
        for beam_index in range(beam):
            token_tuple = tuple(int(v) for v in sid_tokens_cpu[row_index, beam_index].tolist())
            item_id = code_to_item.get(token_tuple)
            if item_id is None or item_id in selected_set or item_id in excluded:
                continue
            selected.append(item_id)
            selected_set.add(item_id)
            if len(selected) == max_k:
                break
        if len(selected) < max_k:
            for item_id in fallback_ids:
                if item_id in selected_set or item_id in excluded:
                    continue
                selected.append(item_id)
                selected_set.add(item_id)
                if len(selected) == max_k:
                    break
        selected_rows.append(selected)
    return selected_rows
