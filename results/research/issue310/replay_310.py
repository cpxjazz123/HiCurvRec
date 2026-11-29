"""Issue #310: traced replay of the two 2018 Stage3 checkpoints.

Read-only. Loads the archived checkpoint (never retrained), rebuilds the exact eval dataset /
collator, and runs the same fixed-length SID beam search with per-step instrumentation. The
archive's per-sample target_rank is reconciled against the replay before the trace is interpreted.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

REPO = Path(".").resolve()
OUT = Path(__file__).resolve().parent
STAGE3_DIR = REPO / "stage3_T5Train"
sys.path.insert(0, str(STAGE3_DIR))

MODELS = {
    "behdcb": {
        "arm": "TIGER_2018_beh_rq",
        "generation": "TIGER_2018_beh_rq/logs/Amazon_2018_Instruments/Nov-29-2026_19-23-18",
        "ckpt": "results/stage3_T5Train/TIGER_2018_beh_rq/ckpt/Amazon_2018_Instruments/Nov-29-2026_19-23-18/HG_Rec_best.pth",
    },
    "brLH": {
        "arm": "TIGER_2018_brLH_rq",
        "generation": "TIGER_2018_brLH_rq/logs/Amazon_2018_Instruments/Nov-30-2026_01-38-13",
        "ckpt": "results/stage3_T5Train/TIGER_2018_brLH_rq/ckpt/Amazon_2018_Instruments/Nov-30-2026_01-38-13/HG_Rec_best.pth",
    },
}
BATCH = 512
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 0  # 0 = full split


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_trainer():
    spec = importlib.util.spec_from_file_location(
        "genrec_stage3_310", STAGE3_DIR / "train_HG-Rec.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["genrec_stage3_310"] = module
    spec.loader.exec_module(module)
    return module


@torch.no_grad()
def traced_search(t5, input_ids, attention_mask, target_tokens, *, beam_size, n_digit,
                  eos_token_id, pad_token_id, decoder_start_token_id, force_first=False):
    """sid_beam_search with per-step tracing of the true prefix; returns tokens + arrays."""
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

    trace = {key: np.full(batch, -1, dtype=np.int64) for key in
             ("L1_rank", "L2_rank", "L3_rank", "L1_beam", "L2_beam", "L3_beam",
              "L1_survived", "L2_survived", "L3_survived")}
    hyp_scores = torch.full((batch, beam), neg, device=device)
    hyp_tokens = torch.full((batch, beam, max_len), pad_token_id, dtype=torch.long, device=device)
    hyp_len = torch.zeros((batch, beam), dtype=torch.long, device=device)
    ranks = torch.arange(2 * beam, device=device).unsqueeze(0)
    example_rows = torch.arange(batch, device=device).unsqueeze(-1) * beam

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

        if cur_len <= 3:  # SID digit steps: trace the true token
            step = cur_len  # 1-based digit index
            prefix_ok = (generated[:, 1:cur_len] == target_rows[:, :cur_len - 1]).all(dim=1)
            prefix_ok = prefix_ok.view(batch, beam)
            scores_view = beam_scores.view(batch, beam)
            best = torch.where(prefix_ok, scores_view,
                               torch.full_like(scores_view, neg)).argmax(dim=1)
            has = prefix_ok.any(dim=1)
            token = target[:, step - 1]
            lp = logprobs.view(batch, beam, vocab)
            chosen = lp[torch.arange(batch, device=device), best, token]
            rank = (lp[torch.arange(batch, device=device), best] > chosen.unsqueeze(1)).sum(dim=1)
            rank = torch.where(has, rank, torch.full_like(rank, -1))
            trace[f"L{step}_rank"] = rank.cpu().numpy()
            trace[f"L{step}_beam"] = torch.where(has, best, torch.full_like(best, -1)).cpu().numpy()

        if force_first and cur_len == 1:
            token = target[:, 0]
            score = logprobs.view(batch, beam, vocab)[:, 0, :].gather(
                1, token.unsqueeze(1)).squeeze(1)
            beam_scores = torch.full((rows,), neg, device=device)
            beam_scores[example_rows.reshape(-1)] = score
            generated = torch.full((rows, max_len), pad_token_id, dtype=torch.long, device=device)
            generated[:, 0] = decoder_start_token_id
            generated[:, 1] = token.repeat_interleave(beam)
            cur_len += 1
            continue

        cand = (logprobs + beam_scores.unsqueeze(-1)).view(batch, beam * vocab)
        top_scores, top_tokens = torch.topk(cand, 2 * beam, dim=-1, largest=True, sorted=True)
        top_beams = torch.div(top_tokens, vocab, rounding_mode="floor")
        top_tokens = top_tokens % vocab

        take_eos = (top_tokens == eos_token_id) & (ranks < beam)
        src_rows = (example_rows + top_beams).reshape(-1)
        new_tokens = generated.index_select(0, src_rows).view(batch, 2 * beam, max_len)
        new_scores = (top_scores / cur_len).masked_fill(~take_eos, neg)
        union_scores = torch.cat([hyp_scores, new_scores], dim=1)
        best_scores, best_idx = torch.topk(union_scores, beam, dim=1)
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

        if cur_len <= 4:  # after writing a digit: does the true prefix survive?
            step = cur_len - 1
            if step <= 3:
                survived = ((generated[:, 1:step + 1] == target_rows[:, :step]).all(dim=1)
                            .view(batch, beam).any(dim=1))
                trace[f"L{step}_survived"] = survived.cpu().numpy()

    final_scores = beam_scores.view(batch, beam) / max_len
    union_scores = torch.cat([hyp_scores, final_scores], dim=1)
    best_scores, best_idx = torch.topk(union_scores, beam, dim=1)
    union_tokens = torch.cat([hyp_tokens, generated.view(batch, beam, max_len)], dim=1)
    union_len = torch.cat(
        [hyp_len, torch.full((batch, beam), max_len, dtype=torch.long, device=device)], dim=1)
    out_tokens = torch.gather(union_tokens, 1, best_idx.unsqueeze(-1).expand(-1, -1, max_len))
    out_len = torch.gather(union_len, 1, best_idx)
    ar = torch.arange(batch, device=device).unsqueeze(1).expand(-1, beam)
    sl = torch.arange(beam, device=device).unsqueeze(0).expand(batch, -1)
    add_eos = out_len < max_len
    out_tokens[ar[add_eos], sl[add_eos], out_len[add_eos]] = eos_token_id
    # final SID slot rank
    matches = (out_tokens[:, :, 1:1 + n_digit] == target.unsqueeze(1)).all(dim=-1)
    in_final = matches.any(dim=1)
    final_rank = torch.where(in_final, matches.float().argmax(dim=1),
                             torch.full((batch,), -1, dtype=torch.long, device=device))
    return out_tokens, trace, in_final.cpu().numpy(), final_rank.cpu().numpy()


def main() -> int:
    device = torch.device("cuda:0")
    trainer = load_trainer()
    report = {"schema": "genrec.issue310.replay/1", "batch": BATCH, "limit": LIMIT}
    datasets = {}
    for name, spec in MODELS.items():
        generation = REPO / "results/stage3_T5Train" / spec["generation"]
        final = json.loads((generation / "test_final.json").read_text())
        config = final["stage3_input_config"]
        ckpt = REPO / spec["ckpt"]
        sid = REPO / final["sid_path"]
        assert sha(sid) == final["sid_sha256"], name
        assert sha(REPO / final["stage2_checkpoint"]) == final["stage2_checkpoint_sha256"], name
        dataset = trainer.GenRecDataset(
            dataset_path=str(REPO / "results/stage0_build_parquet_2018/test.parquet"),
            code_path=str(sid), mode="evaluation",
            codebook_size=config["codebook_size"], max_len=config["max_len"],
            PAD_TOKEN=config["pad_token_id"], n_user_tokens=config["n_user_tokens"])
        config["dataset_path"] = str(REPO / "results/stage0_build_parquet_2018")
        config["vocab_size"] = dataset.vocab_size
        config["eos_token_id"] = dataset.eos_token
        model = trainer.HG_Rec(config).to(device)
        state = torch.load(ckpt, map_location=device)
        model.load_state_dict(state)
        model.eval()
        t5 = model.model
        collator = trainer.make_sample_collator(dataset, include_eval_metadata=True)
        loader = trainer.GenRecDataLoader(
            dataset, batch_size=BATCH, shuffle=False, sample_collator=collator,
            max_token_seq_len=dataset.max_token_seq_len, include_seen=True,
            num_workers=0, pin_memory=True)
        archived = [json.loads(line) for line in
                    (generation / "predictions/rank0.jsonl").open() if line.strip()]
        archived_rank = np.array([row["target_rank"] if row["target_rank"] is not None else -1
                                  for row in archived], dtype=np.int64)
        from gpu_selection import build_code_tables
        code_keys, code_items = build_code_tables(dataset.code_to_item, dataset.max_sid_token, device)
        n_items = int(max(dataset.item_to_code.keys())) + 1
        fallback = torch.tensor(list(dataset.fallback_item_ids), dtype=torch.long, device=device)
        collected = {key: [] for key in
                     ("L1_rank", "L2_rank", "L3_rank", "L1_survived", "L2_survived",
                      "L3_survived", "L1_beam", "L2_beam", "L3_beam")}
        hits, replay_rank, sid_in_final, sid_final_rank = [], [], [], []
        forced_hits = []
        done = 0
        from gpu_selection import select_items as _select
        for batch in loader:
            if LIMIT and done >= LIMIT:
                break
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            target_tokens = batch["labels"][:, :dataset.n_digit]
            target_items = batch["target_item"].to(device)
            seen_items = batch["seen_item_ids"].to(device)
            seen_mask = batch["seen_mask"].to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out_tokens, trace, in_final, final_rank = traced_search(
                    t5, input_ids, attention_mask, target_tokens,
                    beam_size=20, n_digit=dataset.n_digit,
                    eos_token_id=t5.config.eos_token_id,
                    pad_token_id=t5.config.pad_token_id,
                    decoder_start_token_id=t5.config.decoder_start_token_id)
                forced_tokens, _, _, _ = traced_search(
                    t5, input_ids, attention_mask, target_tokens,
                    beam_size=20, n_digit=dataset.n_digit,
                    eos_token_id=t5.config.eos_token_id,
                    pad_token_id=t5.config.pad_token_id,
                    decoder_start_token_id=t5.config.decoder_start_token_id,
                    force_first=True)
            sid_tokens = out_tokens[:, :, 1:1 + dataset.n_digit]
            selected, _ = _select(sid_tokens, code_keys, code_items, n_items, 10,
                                  seen_items=seen_items, seen_mask=seen_mask,
                                  fallback=fallback, max_token=dataset.max_sid_token)
            hit = selected.eq(target_items.unsqueeze(1))
            hit_any = hit.any(dim=1)
            rank = torch.where(hit_any, hit.float().argmax(dim=1),
                               torch.full_like(target_items, -1))
            hits.append(hit_any.cpu().numpy())
            replay_rank.append(rank.cpu().numpy())
            sid_in_final.append(in_final)
            sid_final_rank.append(final_rank)
            for key in collected:
                collected[key].append(trace[key])
            f_sid = forced_tokens[:, :, 1:1 + dataset.n_digit]
            f_sel, _ = _select(f_sid, code_keys, code_items, n_items, 10,
                               seen_items=seen_items, seen_mask=seen_mask,
                               fallback=fallback, max_token=dataset.max_sid_token)
            forced_hits.append(f_sel.eq(target_items.unsqueeze(1)).any(dim=1).cpu().numpy())
            done += int(input_ids.shape[0])
            if done % 5120 == 0:
                print(f"{name}: {done} rows", flush=True)
        arrays = {key: np.concatenate(values) for key, values in collected.items()}
        arrays["hit"] = np.concatenate(hits)
        arrays["replay_rank"] = np.concatenate(replay_rank)
        arrays["sid_in_final"] = np.concatenate(sid_in_final).astype(np.int64)
        arrays["sid_final_rank"] = np.concatenate(sid_final_rank)
        arrays["forced_hit"] = np.concatenate(forced_hits)
        arrays["archived_rank"] = archived_rank[:len(arrays["hit"])]
        np.savez_compressed(OUT / f"TRACE_{name}.npz", **arrays)
        diff = int((arrays["hit"].astype(np.int64) != (arrays["archived_rank"] >= 0)).sum())
        rank_diff = int((arrays["replay_rank"] != arrays["archived_rank"]).sum())
        report[name] = {
            "arm": spec["arm"], "generation": spec["generation"],
            "ckpt_sha256": sha(ckpt), "sid_sha256": final["sid_sha256"],
            "rows": int(len(arrays["hit"])),
            "replay_r10": float(arrays["hit"].mean()),
            "archived_r10": float((arrays["archived_rank"] >= 0).mean()),
            "hit_mismatch": diff, "rank_mismatch": rank_diff,
            "sid_in_final_rate": float(arrays["sid_in_final"].mean()),
            "forced_first_hit_rate": float(arrays["forced_hit"].mean()),
        }
        print(f"{name}: rows={len(arrays['hit'])} replay_r10={report[name]['replay_r10']:.6f} "
              f"archived={report[name]['archived_r10']:.6f} hit_mismatch={diff} "
              f"rank_mismatch={rank_diff}", flush=True)
        del model
        torch.cuda.empty_cache()
    (OUT / "REPLAY_310.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
