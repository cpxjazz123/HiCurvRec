"""Fixed-length SID beam search, bit-compatible with HF ``generate()`` for T5 SID decoding.

The Stage3 test generates exactly ``n_digit + 1`` new tokens per user (SOS + SID tokens).
``model.generate(num_beams=20, max_new_tokens=n_digit+1)`` spends much of its wall time in the
generic beam machinery: per-step input-id bookkeeping, the Python ``BeamSearchScorer`` and the
``StoppingCriteria``. This module reproduces the scorer's semantics exactly
(``length_penalty=1.0``, ``early_stopping=False``, ``decoder_prompt_len=0``) while removing the
generic overhead:

* the encoder runs once per batch and its K/V are shared by every beam;
* the decoder is called incrementally through an HF ``past_key_values`` cache;
* tokens are written into one preallocated [batch*beam, max_len] tensor;
* ``torch.topk`` over the small vocab (791) is the only candidate search.

Equality is checked empirically by ``results/research/issue290/beam_parity.py``: the generated
SID tokens must match ``generate()`` row for row on real eval batches.
"""
from __future__ import annotations


def normalized_gap(parent_score, token_lp, cut, step):
    return cut - parent_score / float(step) - token_lp / float(step)


def sibling_count(slot_beams, fill, best):
    return ((slot_beams == best.unsqueeze(1)) & fill).sum(dim=1)

import torch


class BeamHypotheses:
    """HF ``BeamHypotheses`` with length_penalty=1.0, early_stopping=False.

    ``score`` is the sum of log-probabilities normalised by ``generated_len`` at insertion,
    exactly as HF compares and finally sorts beams.
    """

    ``score`` is the sum of log-probabilities normalised by ``generated_len`` at insertion,
    exactly as HF compares and finally sorts beams.
    """

    def __init__(self, num_beams: int):
        self.num_beams = int(num_beams)
        self.beams: list[tuple[float, torch.Tensor]] = []
        self.worst_score = float("inf")

    def __len__(self) -> int:
        return len(self.beams)

    def add(self, tokens: torch.Tensor, sum_logprob: float, generated_len: int) -> None:
        score = float(sum_logprob) / max(int(generated_len), 1)
        if len(self) < self.num_beams or score > self.worst_score:
            self.beams.append((score, tokens))
            if len(self) > self.num_beams:
                self.beams.sort(key=lambda item: item[0], reverse=True)
                self.beams.pop()
            self.worst_score = min(score for score, _ in self.beams)

    def finalize(self) -> list[tuple[float, torch.Tensor]]:
        return sorted(self.beams, key=lambda item: item[0], reverse=True)


@torch.no_grad()
def sid_beam_search_reference(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    beam_size: int,
    n_digit: int,
    eos_token_id: int,
    pad_token_id: int,
    decoder_start_token_id: int,
) -> torch.Tensor:
    """Return ``[batch, beam, 1 + n_digit + 1]`` tokens in ``generate()``'s order.

    A finished hypothesis is emitted as ``prefix + [eos] + [pad]*``, an open one keeps its
    generated tokens and is padded with ``pad`` to ``max_len``; ``evaluate`` then slices
    ``[:, :, 1:1+n_digit]`` exactly as it does for ``generate()``.
    """
    batch = int(input_ids.shape[0])
    beam = int(beam_size)
    vocab = int(model.config.vocab_size)
    max_len = 1 + int(n_digit) + 1
    device = input_ids.device

    encoder_out = model.get_encoder()(input_ids=input_ids, attention_mask=attention_mask)
    encoder_hidden = encoder_out.last_hidden_state.repeat_interleave(beam, dim=0)
    enc_mask = attention_mask.repeat_interleave(beam, dim=0)

    beam_scores = torch.full((batch, beam), -1e9, device=device)
    beam_scores[:, 0] = 0.0
    beam_scores = beam_scores.reshape(-1)
    hypotheses = [BeamHypotheses(beam) for _ in range(batch)]
    generated = torch.full((batch * beam, max_len), pad_token_id, dtype=torch.long, device=device)
    generated[:, 0] = decoder_start_token_id

    past_key_values = None
    cur_len = 1  # the decoder start token has been consumed
    while cur_len < max_len:
        decoder_input = generated[:, cur_len - 1 : cur_len]
        decoder_out = model.decoder(
            input_ids=decoder_input,
            encoder_hidden_states=encoder_hidden,
            encoder_attention_mask=enc_mask,
            past_key_values=past_key_values,
            use_cache=True,
        )
        past_key_values = decoder_out.past_key_values
        # T5ForConditionalGeneration.forward scales the decoder output by d_model**-0.5 before
        # lm_head when the embeddings are tied (the default); without it the softmax temperature
        # is wrong and the beam scores diverge from generate().
        hidden = decoder_out.last_hidden_state[:, -1]
        if getattr(model.config, "tie_word_embeddings", True):
            hidden = hidden * (model.config.d_model ** -0.5)
        logits = model.lm_head(hidden).float()
        logprobs = torch.log_softmax(logits, dim=-1)
        next_token_scores = (logprobs + beam_scores.unsqueeze(-1)).reshape(batch, beam * vocab)
        # deterministic tie-break: the stable sort keeps the (parent beam, token) index order
        # for equal scores, so the eval and a read-only replay agree exactly on ties
        _sorted, _idx = torch.sort(next_token_scores, dim=-1, descending=True, stable=True)
        topk_scores, topk_tokens = _sorted[:, :2 * beam], _idx[:, :2 * beam]
        topk_beams = torch.div(topk_tokens, vocab, rounding_mode="floor")
        topk_tokens = topk_tokens % vocab

        next_scores = torch.zeros((batch, beam), device=device)
        next_tokens = torch.zeros((batch, beam), dtype=torch.long, device=device)
        next_beams = torch.zeros((batch, beam), dtype=torch.long, device=device)
        for b in range(batch):
            sent = 0
            for rank in range(2 * beam):
                if sent >= beam:
                    break
                token = int(topk_tokens[b, rank])
                beam_idx = int(topk_beams[b, rank])
                score = float(topk_scores[b, rank])
                if token == eos_token_id:
                    # HF stores the prefix (without EOS), normalised by the tokens so far;
                    # candidates worse than the top beam never create a hypothesis.
                    if rank < beam:
                        hypotheses[b].add(generated[b * beam + beam_idx].clone(), score, cur_len)
                    continue
                next_scores[b, sent] = score
                next_tokens[b, sent] = token
                next_beams[b, sent] = beam_idx
                sent += 1

        beam_rows = torch.arange(batch, device=device).unsqueeze(-1) * beam
        src = (beam_rows + next_beams).reshape(-1)
        generated = generated.index_select(0, src)
        generated[:, cur_len] = next_tokens.reshape(-1)
        if past_key_values is not None:
            # HF's reorder_cache: the cached K/V rows must follow the same beam permutation.
            past_key_values = tuple(
                tuple(t.index_select(0, src) for t in layer) for layer in past_key_values
            )
        beam_scores = next_scores.reshape(-1)
        cur_len += 1

    rows = torch.full((batch, beam, max_len), pad_token_id, dtype=torch.long, device=device)
    for b in range(batch):
        for beam_idx in range(beam):
            hypotheses[b].add(generated[b * beam + beam_idx].clone(), float(beam_scores[b * beam + beam_idx]), max_len)
        ordered = hypotheses[b].finalize()
        if len(ordered) < beam:
            ordered = ordered + [ordered[-1]] * (beam - len(ordered))
        for slot, (_, tokens) in enumerate(ordered[:beam]):
            rows[b, slot, : tokens.shape[0]] = tokens
    return rows


@torch.no_grad()
def sid_beam_search(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    beam_size: int,
    n_digit: int,
    eos_token_id: int,
    pad_token_id: int,
    decoder_start_token_id: int,
    target_tokens: torch.Tensor | None = None,
) -> torch.Tensor or tuple:
    """Vectorised scorer: identical beam semantics, no per-row Python loop.

    Every step runs one topk over [batch, beam*vocab], one cumulative-sum slot fill, one
    top-B hypothesis merge -- all tensor ops across the whole batch. Negatives are -inf, so
    the sentinel scores never out-rank a real hypothesis.
    """
    batch = int(input_ids.shape[0])
    beam = int(beam_size)
    vocab = int(model.config.vocab_size)
    max_len = 1 + int(n_digit) + 1
    device = input_ids.device
    rows = batch * beam
    neg = torch.finfo(torch.float32).min

    encoder_hidden = model.get_encoder()(
        input_ids=input_ids, attention_mask=attention_mask
    ).last_hidden_state.repeat_interleave(beam, dim=0)
    enc_mask = attention_mask.repeat_interleave(beam, dim=0)

    beam_scores = torch.full((batch, beam), -1e9, device=device)
    beam_scores[:, 0] = 0.0
    beam_scores = beam_scores.reshape(-1)
    generated = torch.full((rows, max_len), pad_token_id, dtype=torch.long, device=device)
    generated[:, 0] = decoder_start_token_id

    hyp_scores = torch.full((batch, beam), neg, device=device)          # empty slot = worst
    hyp_tokens = torch.full((batch, beam, max_len), pad_token_id, dtype=torch.long, device=device)
    hyp_len = torch.zeros((batch, beam), dtype=torch.long, device=device)
    ranks = torch.arange(2 * beam, device=device).unsqueeze(0)
    example_rows = torch.arange(batch, device=device).unsqueeze(-1) * beam

    target_rows = None
    trace = None
    if target_tokens is not None:
        target_rows = target_tokens.to(device).long().repeat_interleave(beam, dim=0)
        trace = {key: torch.full((batch,), -1, dtype=torch.long, device=device) for key in
                 ("L1_rank", "L2_rank", "L3_rank", "L1_beam", "L2_beam", "L3_beam",
                  "L1_survived", "L2_survived", "L3_survived",
                  "L1_parent_score", "L2_parent_score", "L3_parent_score",
                  "L1_token_lp", "L2_token_lp", "L3_token_lp",
                  "L1_cut", "L2_cut", "L3_cut",
                  "L1_sib", "L2_sib", "L3_sib",
                  "L1_gap", "L2_gap", "L3_gap")}

    past_key_values = None
    cur_len = 1
    while cur_len < max_len:
        decoder_out = model.decoder(
            input_ids=generated[:, cur_len - 1 : cur_len],
            encoder_hidden_states=encoder_hidden,
            encoder_attention_mask=enc_mask,
            past_key_values=past_key_values,
            use_cache=True,
        )
        past_key_values = decoder_out.past_key_values
        hidden = decoder_out.last_hidden_state[:, -1]
        if getattr(model.config, "tie_word_embeddings", True):
            hidden = hidden * (model.config.d_model ** -0.5)
        logprobs = torch.log_softmax(model.lm_head(hidden).float(), dim=-1)
        if target_rows is not None and cur_len <= 3:
            step = cur_len
            prefix_ok = (generated[:, 1:cur_len] == target_rows[:, :cur_len - 1]).all(dim=1)
            prefix_ok = prefix_ok.view(batch, beam)
            scores_view = beam_scores.view(batch, beam)
            best = torch.where(prefix_ok, scores_view,
                               torch.full_like(scores_view, neg)).argmax(dim=1)
            has = prefix_ok.any(dim=1)
            token = target_tokens.to(device).long()[:, step - 1]
            lp = logprobs.view(batch, beam, vocab)
            chosen = lp[torch.arange(batch, device=device), best, token]
            rank = (lp[torch.arange(batch, device=device), best] > chosen.unsqueeze(1)).sum(dim=1)
            trace[f"L{step}_rank"] = torch.where(has, rank, torch.full_like(rank, -1))
            trace[f"L{step}_beam"] = torch.where(has, best, torch.full_like(best, -1))
            parent_score = scores_view[torch.arange(batch, device=device), best]
            trace[f"L{step}_parent_score"] = torch.where(
                has, torch.round(parent_score * 1000.0).long(),
                torch.full_like(parent_score, -1, dtype=torch.long))
            trace[f"L{step}_token_lp"] = torch.where(
                has, torch.round(chosen * 1000.0).long(),
                torch.full_like(chosen, -1, dtype=torch.long))
        cand = (logprobs + beam_scores.unsqueeze(-1)).view(batch, beam * vocab)
        _sorted, _idx = torch.sort(cand, dim=-1, descending=True, stable=True)
        top_scores, top_tokens = _sorted[:, :2 * beam], _idx[:, :2 * beam]
        top_beams = torch.div(top_tokens, vocab, rounding_mode="floor")
        top_tokens = top_tokens % vocab

        # --- hypotheses: EOS candidates in the top beam ranks, stored prefix-only ---
        take_eos = (top_tokens == eos_token_id) & (ranks < beam)
        if True:  # unconditional vectorised merge: no host <-> device sync per step
            src_rows = (example_rows + top_beams).reshape(-1)
            new_tokens = generated.index_select(0, src_rows).view(batch, 2 * beam, max_len)
            new_scores = (top_scores / cur_len).masked_fill(~take_eos, neg)
            union_scores = torch.cat([hyp_scores, new_scores], dim=1)
            _sorted, _idx = torch.sort(union_scores, dim=1, descending=True, stable=True)
            best_scores, best_idx = _sorted[:, :beam], _idx[:, :beam]
            union_tokens = torch.cat([hyp_tokens, new_tokens], dim=1)
            union_len = torch.cat(
                [hyp_len, torch.where(take_eos, torch.full_like(top_tokens, cur_len), torch.zeros_like(top_tokens))],
                dim=1,
            )
            hyp_tokens = torch.gather(
                union_tokens, 1, best_idx.unsqueeze(-1).expand(-1, -1, max_len))
            hyp_len = torch.gather(union_len, 1, best_idx)
            hyp_scores = best_scores

        # --- slot fill: first beam non-EOS candidates in rank order ---
        keep = ~(top_tokens == eos_token_id)
        slot = torch.cumsum(keep.long(), dim=1) - 1
        fill = keep & (slot < beam)
        bidx = torch.arange(batch, device=device).unsqueeze(1).expand_as(top_scores)
        slot_scores = torch.zeros((batch, beam), device=device)
        slot_tokens = torch.zeros((batch, beam), dtype=torch.long, device=device)
        slot_beams = torch.zeros((batch, beam), dtype=torch.long, device=device)
        slot_scores[bidx[fill], slot[fill]] = top_scores[fill]
        slot_tokens[bidx[fill], slot[fill]] = top_tokens[fill]
        slot_beams[bidx[fill], slot[fill]] = top_beams[fill]

        src = (example_rows + slot_beams).reshape(-1)
        generated = generated.index_select(0, src)
        generated[:, cur_len] = slot_tokens.reshape(-1)
        beam_scores = slot_scores.reshape(-1)
        past_key_values = tuple(
            tuple(t.index_select(0, src) for t in layer) for layer in past_key_values
        )
        if target_rows is not None and cur_len <= 3:
            cut = best_scores[:, -1]
            sib = sibling_count(slot_beams, fill, best)
            gap = normalized_gap(parent_score, chosen, cut, cur_len)
            trace[f"L{cur_len}_cut"] = torch.where(
                has, torch.round(cut * 1000.0).long(),
                torch.full_like(cut, -1, dtype=torch.long))
            trace[f"L{cur_len}_sib"] = torch.where(
                has, sib.long(), torch.full_like(sib, -1, dtype=torch.long))
            trace[f"L{cur_len}_gap"] = torch.where(
                has, torch.round(gap * 1000.0).long(),
                torch.full_like(gap, -1, dtype=torch.long))
        cur_len += 1
        if target_rows is not None and cur_len - 1 <= 3:
            step = cur_len - 1
            survived = ((generated[:, 1:step + 1] == target_rows[:, :step]).all(dim=1)
                        .view(batch, beam).any(dim=1))
            trace[f"L{step}_survived"] = survived.long()

    # --- finalize: open beams join the store, then order by normalised score ---
    final_scores = beam_scores.view(batch, beam) / max_len
    union_scores = torch.cat([hyp_scores, final_scores], dim=1)
    _sorted, _idx = torch.sort(union_scores, dim=1, descending=True, stable=True)
    best_scores, best_idx = _sorted[:, :beam], _idx[:, :beam]
    union_tokens = torch.cat([hyp_tokens, generated.view(batch, beam, max_len)], dim=1)
    union_len = torch.cat(
        [hyp_len, torch.full((batch, beam), max_len, dtype=torch.long, device=device)], dim=1)
    out_tokens = torch.gather(union_tokens, 1, best_idx.unsqueeze(-1).expand(-1, -1, max_len))
    out_len = torch.gather(union_len, 1, best_idx)
    ar = torch.arange(batch, device=device).unsqueeze(1).expand(-1, beam)
    sl = torch.arange(beam, device=device).unsqueeze(0).expand(batch, -1)
    add_eos = out_len < max_len
    out_tokens[ar[add_eos], sl[add_eos], out_len[add_eos]] = eos_token_id
    if trace is not None:
        return out_tokens, trace
    return out_tokens
