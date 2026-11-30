"""Issue #341 C4: read-only replay that extracts the same-parent-L1 L2 beam competitors.

For every test row whose true first-level token is still in the beam at the L2 step, the script
records the same-parent L2 tokens whose cumulative candidate score exceeds the true L2's: the ones
that actually occupy the 20 candidate slots, the top-40 near misses, and the exact-score ties. It
also re-verifies the replay against the archived predictions (the per-row target_rank must match
exactly) before writing anything. The checkpoint and the SID are opened read-only.

    python3 results/research/issue341/competitors_341.py TIGER_2018_hardT_rq \
        --generation Amazon_2018_Instruments/Nov-30-2026_15-14-00
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
STAGE3_DIR = REPO / "stage3_T5Train"
ISSUE139 = REPO / "results/research/issue139"
sys.path.insert(0, str(STAGE3_DIR))
sys.path.insert(0, str(ISSUE139))
BATCH = 512
MAXC = 24


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


dt = _load("genrec_issue139_decode_trace", ISSUE139 / "decode_trace.py")


@torch.no_grad()
def beam_with_competitors(t5, input_ids, attention_mask, target_tokens, *, beam_size, n_digit,
                          eos_token_id, pad_token_id, decoder_start_token_id):
    """sid_beam_search + L2 competition extraction; returns tokens, rank, and the per-row records."""
    batch = int(input_ids.shape[0])
    beam = int(beam_size)
    vocab = int(t5.config.vocab_size)
    max_len = 1 + int(n_digit) + 1
    device = input_ids.device
    rows = batch * beam
    neg = torch.finfo(torch.float32).min
    target = target_tokens.to(device).long()
    target_rows = target.repeat_interleave(beam, dim=0)
    encoder_hidden = t5.get_encoder()(input_ids=input_ids, attention_mask=attention_mask
                                      ).last_hidden_state.repeat_interleave(beam, dim=0)
    enc_mask = attention_mask.repeat_interleave(beam, dim=0)
    beam_scores = torch.full((batch, beam), -1e9, device=device)
    beam_scores[:, 0] = 0.0
    beam_scores = beam_scores.reshape(-1)
    generated = torch.full((rows, max_len), pad_token_id, dtype=torch.long, device=device)
    generated[:, 0] = decoder_start_token_id
    hyp_scores = torch.full((batch, beam), neg, device=device)
    hyp_tokens = torch.full((batch, beam, max_len), pad_token_id, dtype=torch.long, device=device)
    hyp_len = torch.zeros((batch, beam), dtype=torch.long, device=device)
    ranks = torch.arange(2 * beam, device=device).unsqueeze(0)
    example_rows = torch.arange(batch, device=device).unsqueeze(-1) * beam
    rec = {}

    past_key_values = None
    cur_len = 1
    while cur_len < max_len:
        decoder_out = t5.decoder(
            input_ids=generated[:, cur_len - 1:cur_len],
            encoder_hidden_states=encoder_hidden,
            encoder_attention_mask=enc_mask,
            past_key_values=past_key_values,
            use_cache=True,
        )
        past_key_values = decoder_out.past_key_values
        hidden = decoder_out.last_hidden_state[:, -1]
        if getattr(t5.config, "tie_word_embeddings", True):
            hidden = hidden * (t5.config.d_model ** -0.5)
        logprobs = torch.log_softmax(t5.lm_head(hidden).float(), dim=-1)

        if cur_len == 2:
            # the true L1 (the first SID token) must still be an open beam slot
            l1_ok = generated[:, 1].view(batch, beam) == target[:, :1]
            rec["l1_in_beam"] = l1_ok.any(dim=1).cpu().numpy()
            has = torch.from_numpy(rec["l1_in_beam"]).to(device)
            parent = torch.where(l1_ok, torch.zeros_like(l1_ok, dtype=torch.long),
                                 torch.full_like(l1_ok, -1, dtype=torch.long)).argmax(dim=1)
            parent = torch.where(has, parent, torch.full_like(parent, -1))
            ar = torch.arange(batch, device=device)
            lp = logprobs.view(batch, beam, vocab)
            chosen = lp[ar.clamp(min=0), parent.clamp(min=0), target[:, 1]]
            true_l2_score = beam_scores.view(batch, beam)[ar.clamp(min=0), parent.clamp(min=0)] + chosen
            # candidate slots: exactly the traced loop's first-beam non-EOS entries of the top 40
            cand = (logprobs + beam_scores.unsqueeze(-1)).view(batch, beam * vocab)
            _sorted, _idx = torch.sort(cand, dim=-1, descending=True, stable=True)
            top_scores, top_tokens = _sorted[:, :2 * beam], _idx[:, :2 * beam]
            top_beams = torch.div(top_tokens, vocab, rounding_mode="floor")
            top_tokens = top_tokens % vocab
            slots = top_tokens != eos_token_id
            keep = slots
            slot = torch.cumsum(keep.long(), dim=1) - 1
            fill = keep & (slot < beam)
            bidx = torch.arange(batch, device=device).unsqueeze(1).expand_as(top_scores)
            slot_scores = torch.zeros((batch, beam), device=device)
            slot_tokens = torch.zeros((batch, beam), dtype=torch.long, device=device)
            slot_beams = torch.zeros((batch, beam), dtype=torch.long, device=device)
            slot_scores[bidx[fill], slot[fill]] = top_scores[fill]
            slot_tokens[bidx[fill], slot[fill]] = top_tokens[fill]
            slot_beams[bidx[fill], slot[fill]] = top_beams[fill]
            ph = parent.clamp(min=0)
            occ_mask = (slot_beams == ph.unsqueeze(1)) & has.unsqueeze(1)
            occ = occ_mask & (slot_scores > true_l2_score.unsqueeze(1))
            near_mask = (top_beams == ph.unsqueeze(1)) & has.unsqueeze(1) & (~fill)
            near = near_mask & (top_tokens != eos_token_id) & (top_scores > true_l2_score.unsqueeze(1))
            tie_n = (lp[ar.clamp(min=0), ph] == chosen.unsqueeze(1)).sum(dim=1) - 1
            in_beam = (slot_beams == ph.unsqueeze(1)) & (slot_tokens == target[:, 1:2]) & has.unsqueeze(1)
            rec["l2_in_beam"] = in_beam.any(dim=1).cpu().numpy()
            rec["l2_rank"] = torch.where(has,
                                         (lp[ar.clamp(min=0), ph] > chosen.unsqueeze(1)).sum(dim=1),
                                         torch.full_like(chosen, -1, dtype=torch.long)).cpu().numpy()
            rec["tie_n"] = torch.where(has, tie_n,
                                       torch.full_like(tie_n, -1)).cpu().numpy()
            occ_n = occ.sum(dim=1)
            near_n = near.sum(dim=1)
            rec["occ_n"] = occ_n.cpu().numpy()
            rec["near_n"] = near_n.cpu().numpy()
            occ_tokens = torch.full((batch, MAXC), -1, dtype=torch.long, device=device)
            near_tokens = torch.full((batch, MAXC), -1, dtype=torch.long, device=device)
            for b in range(batch):
                if not bool(has[b].item()):
                    continue
                os_ = slot_tokens[b][occ[b]]
                ns_ = top_tokens[b][near[b]]
                if os_.numel():
                    occ_tokens[b, :min(MAXC, os_.numel())] = os_[:MAXC]
                if ns_.numel():
                    near_tokens[b, :min(MAXC, ns_.numel())] = ns_[:MAXC]
            rec["occ_tokens"] = occ_tokens.cpu().numpy()
            rec["near_tokens"] = near_tokens.cpu().numpy()

        if cur_len <= 3:
            step = cur_len
            lp = logprobs.view(batch, beam, vocab)
            prefix_ok = (generated[:, 1:cur_len] == target_rows[:, :cur_len - 1]).all(dim=1)
            prefix_ok = prefix_ok.view(batch, beam)
            scores_view = beam_scores.view(batch, beam)
            best = torch.where(prefix_ok, scores_view, torch.full_like(scores_view, neg)).argmax(dim=1)
            has_ = prefix_ok.any(dim=1)
            token = target[:, step - 1]
            chosen_ = lp[torch.arange(batch, device=device), best, token]
            rank = (lp[torch.arange(batch, device=device), best] > chosen_.unsqueeze(1)).sum(dim=1)
            rank = torch.where(has_, rank, torch.full_like(rank, -1))
            rec[f"L{step}_rank"] = rank.cpu().numpy()
            rec[f"L{step}_survived"] = ((generated[:, 1:step + 1] == target_rows[:, :step]).all(dim=1)
                                        .view(batch, beam).any(dim=1)).cpu().numpy()
            rec[f"L{step}_beam"] = torch.where(has_, best, torch.full_like(best, -1)).cpu().numpy()

        cand = (logprobs + beam_scores.unsqueeze(-1)).view(batch, beam * vocab)
        _sorted, _idx = torch.sort(cand, dim=-1, descending=True, stable=True)
        top_scores, top_tokens = _sorted[:, :2 * beam], _idx[:, :2 * beam]
        top_beams = torch.div(top_tokens, vocab, rounding_mode="floor")
        top_tokens = top_tokens % vocab
        take_eos = (top_tokens == eos_token_id) & (ranks < beam)
        src_rows = (example_rows + top_beams).reshape(-1)
        new_tokens = generated.index_select(0, src_rows).view(batch, 2 * beam, max_len)
        new_scores = (top_scores / cur_len).masked_fill(~take_eos, neg)
        union_scores = torch.cat([hyp_scores, new_scores], dim=1)
        _s2, _i2 = torch.sort(union_scores, dim=1, descending=True, stable=True)
        best_scores, best_idx = _s2[:, :beam], _i2[:, :beam]
        union_tokens = torch.cat([hyp_tokens, new_tokens], dim=1)
        union_len = torch.cat(
            [hyp_len, torch.where(take_eos, torch.full_like(top_tokens, cur_len),
                                  torch.zeros_like(top_tokens))], dim=1)
        hyp_tokens = torch.gather(union_tokens, 1, best_idx.unsqueeze(-1).expand(-1, -1, max_len))
        hyp_len = torch.gather(union_len, 1, best_idx)
        hyp_scores = best_scores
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
        past_key_values = tuple(tuple(t.index_select(0, src) for t in layer)
                                for layer in past_key_values)
        cur_len += 1

    final_scores = beam_scores.view(batch, beam) / max_len
    union_scores = torch.cat([hyp_scores, final_scores], dim=1)
    _s3, _i3 = torch.sort(union_scores, dim=1, descending=True, stable=True)
    best_scores, best_idx = _s3[:, :beam], _i3[:, :beam]
    union_tokens = torch.cat([hyp_tokens, generated.view(batch, beam, max_len)], dim=1)
    union_len = torch.cat(
        [hyp_len, torch.full((batch, beam), max_len, dtype=torch.long, device=device)], dim=1)
    out_tokens = torch.gather(union_tokens, 1, best_idx.unsqueeze(-1).expand(-1, -1, max_len))
    out_len = torch.gather(union_len, 1, best_idx)
    ar = torch.arange(batch, device=device).unsqueeze(1).expand(-1, beam)
    sl = torch.arange(beam, device=device).unsqueeze(0).expand(batch, -1)
    add_eos = out_len < max_len
    out_tokens[ar[add_eos], sl[add_eos], out_len[add_eos]] = eos_token_id
    return out_tokens, rec


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("arm")
    parser.add_argument("--generation", required=True)
    args = parser.parse_args()
    stage3_root = REPO / "results/stage3_T5Train" / args.arm
    generation = None
    for candidate in (Path(args.generation), stage3_root / args.generation,
                      stage3_root / "logs" / args.generation):
        if (candidate / "test_final.json").is_file():
            generation = candidate.resolve()
            break
    if generation is None:
        raise SystemExit("generation not found")
    final = json.loads((generation / "test_final.json").read_text())
    config = final["stage3_input_config"]
    checkpoint = Path(final["best_checkpoint"]).resolve()
    sid = Path(final["sid_path"]).resolve()
    if dt.sha(sid) != final["sid_sha256"]:
        raise SystemExit("SID sha256 mismatch")
    archived = dt.load_archived_predictions(generation)
    archived_rank = np.array([row["target_rank"] if row["target_rank"] is not None else -1
                              for row in archived], dtype=np.int64)
    archived_global = np.array([int(row["global_row"]) for row in archived], dtype=np.int64)

    device = torch.device("cuda:0")
    trainer = dt.load_trainer("genrec_stage3_competitors_%s" % args.arm)
    dataset = trainer.GenRecDataset(
        dataset_path=str(REPO / "results/stage0_build_parquet_2018/test.parquet"),
        code_path=str(sid), mode="evaluation",
        codebook_size=config["codebook_size"], max_len=config["max_len"],
        PAD_TOKEN=config["pad_token_id"], n_user_tokens=config["n_user_tokens"])
    config["dataset_path"] = str(REPO / "results/stage0_build_parquet_2018")
    config["vocab_size"] = dataset.vocab_size
    config["eos_token_id"] = dataset.eos_token
    model = trainer.HG_Rec(config).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()
    t5 = model.model
    collator = trainer.make_sample_collator(dataset, include_eval_metadata=True)
    loader = trainer.GenRecDataLoader(
        dataset, batch_size=BATCH, shuffle=False, sample_collator=collator,
        max_token_seq_len=dataset.max_token_seq_len, include_seen=True,
        num_workers=0, pin_memory=True)
    from gpu_selection import build_code_tables, select_items
    code_keys, code_items = build_code_tables(dataset.code_to_item, dataset.max_sid_token, device)
    n_items = int(max(dataset.item_to_code.keys())) + 1
    fallback = torch.tensor(list(dataset.fallback_item_ids), dtype=torch.long, device=device)
    keys = ("l1_in_beam", "l2_in_beam", "l2_rank", "tie_n", "occ_n", "near_n",
            "occ_tokens", "near_tokens", "L1_rank", "L1_beam", "L2_rank", "L2_beam", "L2_survived")
    cols = {key: [] for key in keys}
    meta = {key: [] for key in ("global_row", "target_item", "true_l1", "true_l2", "true_l3",
                                "hit", "item_rank")}
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        target_tokens = batch["labels"][:, :dataset.n_digit]
        target_items = batch["target_item"].to(device)
        seen_items = batch["seen_item_ids"].to(device)
        seen_mask = batch["seen_mask"].to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out_tokens, rec = beam_with_competitors(
                t5, input_ids, attention_mask, target_tokens,
                beam_size=20, n_digit=dataset.n_digit, eos_token_id=t5.config.eos_token_id,
                pad_token_id=t5.config.pad_token_id,
                decoder_start_token_id=t5.config.decoder_start_token_id)
        selected, _ = select_items(
            out_tokens[:, :, 1:1 + dataset.n_digit], code_keys, code_items, n_items, 10,
            seen_items=seen_items, seen_mask=seen_mask, fallback=fallback,
            max_token=dataset.max_sid_token)
        hit = selected.eq(target_items.unsqueeze(1))
        hit_any = hit.any(dim=1)
        rank = torch.where(hit_any, hit.float().argmax(dim=1), torch.full_like(target_items, -1))
        n0 = sum(len(x) for x in meta["hit"])
        meta["global_row"].append(batch["global_row"].numpy() if "global_row" in batch
                                  else np.arange(n0, n0 + len(hit_any)))
        meta["target_item"].append(target_items.cpu().numpy())
        tt = target_tokens.cpu().numpy()
        meta["true_l1"].append(tt[:, 0]); meta["true_l2"].append(tt[:, 1]); meta["true_l3"].append(tt[:, 2])
        meta["hit"].append(hit_any.cpu().numpy()); meta["item_rank"].append(rank.cpu().numpy())
        for key in keys:
            cols[key].append(rec[key])
    order = np.argsort(np.concatenate(meta["global_row"]).astype(np.int64), kind="stable")
    out = {key: np.concatenate(vals)[order] for key, vals in {**cols, **meta}.items()}
    out["l1_in_beam"] = out["l1_in_beam"].astype(np.int64)
    out["l2_in_beam"] = out["l2_in_beam"].astype(np.int64)
    out["hit"] = out["hit"].astype(np.int64)
    if not np.array_equal(out["global_row"].astype(np.int64), archived_global):
        raise SystemExit("replay rows do not align with the archived predictions")
    rank_diff = int((out["item_rank"] != archived_rank).sum())
    if rank_diff:
        raise SystemExit("replay does not reproduce the archived ranks (%d)" % rank_diff)
    summary = {
        "rows": int(len(out["hit"])),
        "r10": float(out["hit"].mean()),
        "rank_mismatches": rank_diff,
        "l1_in_beam": int(out["l1_in_beam"].sum()),
        "l2_in_beam": int(out["l2_in_beam"].sum()),
        "with_competitors": int((out["occ_n"] > 0).sum()),
        "with_near": int((out["near_n"] > 0).sum()),
        "with_ties": int((out["tie_n"] > 0).sum()),
        "occ_total": int(out["occ_n"].sum()),
    }
    target = HERE / ("COMPETITORS_%s.npz" % args.arm)
    np.savez_compressed(target, **out)
    (HERE / ("COMPETITORS_%s.json" % args.arm)).write_text(json.dumps(summary, indent=1))
    print(json.dumps({"arm": args.arm, "generation": str(generation.relative_to(REPO)),
                      "output": str(target.relative_to(REPO)), "summary": summary}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
