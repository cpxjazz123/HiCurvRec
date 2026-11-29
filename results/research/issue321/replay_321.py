"""Issue #321: the downstream recoverability of a forced true-L2 beam prefix."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(".").resolve()
OUT = Path(__file__).resolve().parent
STAGE3 = REPO / "stage3_T5Train"
sys.path.insert(0, str(REPO / "results/research/issue139"))
MODELS = {
    "base": ("TIGER_2018_base_rq", "TIGER_2018_base_rq/logs/Amazon_2018_Instruments/Nov-29-2026_17-30-44"),
    "rq": ("TIGER_2018_rq", "TIGER_2018_rq/logs/Amazon_2018_Instruments/Nov-29-2026_16-13-18"),
    "beh2ad": ("TIGER_2018_beh_rq", "TIGER_2018_beh_rq/logs/Amazon_2018_Instruments/Nov-29-2026_18-06-33"),
    "behdcb": ("TIGER_2018_beh_rq", "TIGER_2018_beh_rq/logs/Amazon_2018_Instruments/Nov-29-2026_19-23-18"),
    "rgeo": ("TIGER_2018_rgeo_rq", "TIGER_2018_rgeo_rq/logs/Amazon_2018_Instruments/Nov-29-2026_21-00-13"),
    "brM2": ("TIGER_2018_brM2_rq", "TIGER_2018_brM2_rq/logs/Amazon_2018_Instruments/Nov-30-2026_00-36-35"),
    "brLH": ("TIGER_2018_brLH_rq", "TIGER_2018_brLH_rq/logs/Amazon_2018_Instruments/Nov-30-2026_01-38-13"),
}
N_ITEMS = 9922
BOOTSTRAP = 2000
SEED = 42


def load_trainer():
    if str(STAGE3) not in sys.path:
        sys.path.insert(0, str(STAGE3))
    spec = importlib.util.spec_from_file_location("genrec_stage3_321", STAGE3 / "train_HG-Rec.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["genrec_stage3_321"] = module
    spec.loader.exec_module(module)
    return module


@torch.no_grad()
def search_force_l2(t5, input_ids, attention_mask, target_tokens, *, beam_size, n_digit,
                    eos_token_id, pad_token_id, decoder_start_token_id):
    """The traced search with the true-L2 injection when the true L1 is present but the L2 pruned."""
    batch = int(input_ids.shape[0]); beam = int(beam_size); vocab = int(t5.config.vocab_size)
    max_len = 1 + int(n_digit) + 1; device = input_ids.device; rows = batch * beam
    neg = torch.finfo(torch.float32).min
    target = target_tokens.to(device).long()
    target_rows = target.repeat_interleave(beam, dim=0)
    encoder_hidden = t5.get_encoder()(input_ids=input_ids, attention_mask=attention_mask
                                      ).last_hidden_state.repeat_interleave(beam, dim=0)
    enc_mask = attention_mask.repeat_interleave(beam, dim=0)
    beam_scores = torch.full((batch, beam), -1e9, device=device); beam_scores[:, 0] = 0.0
    beam_scores = beam_scores.reshape(-1)
    generated = torch.full((rows, max_len), pad_token_id, dtype=torch.long, device=device)
    generated[:, 0] = decoder_start_token_id
    hyp_scores = torch.full((batch, beam), neg, device=device)
    hyp_tokens = torch.full((batch, beam, max_len), pad_token_id, dtype=torch.long, device=device)
    hyp_len = torch.zeros((batch, beam), dtype=torch.long, device=device)
    ranks = torch.arange(2 * beam, device=device).unsqueeze(0)
    example_rows = torch.arange(batch, device=device).unsqueeze(-1) * beam
    trace = {key: np.full(batch, -1, dtype=np.int64) for key in
             ("L1_rank", "L2_rank", "L3_rank", "L1_survived", "L2_survived", "L3_survived")}
    l2_pruned_no_inject = torch.zeros(batch, dtype=torch.bool)
    injected = torch.zeros(batch, dtype=torch.bool)
    past = None; cur_len = 1
    while cur_len < max_len:
        decoder_out = t5.decoder(input_ids=generated[:, cur_len - 1:cur_len],
                                 encoder_hidden_states=encoder_hidden,
                                 encoder_attention_mask=enc_mask,
                                 past_key_values=past, use_cache=True)
        past = decoder_out.past_key_values
        hidden = decoder_out.last_hidden_state[:, -1]
        if getattr(t5.config, "tie_word_embeddings", True):
            hidden = hidden * (t5.config.d_model ** -0.5)
        logprobs = torch.log_softmax(t5.lm_head(hidden).float(), dim=-1)
        if cur_len <= 3:
            step = cur_len
            prefix_ok = (generated[:, 1:cur_len] == target_rows[:, :cur_len - 1]).all(dim=1)
            prefix_ok = prefix_ok.view(batch, beam)
            scores_view = beam_scores.view(batch, beam)
            best = torch.where(prefix_ok, scores_view, torch.full_like(scores_view, neg)).argmax(1)
            has = prefix_ok.any(dim=1)
            token = target[:, step - 1]
            lp = logprobs.view(batch, beam, vocab)
            chosen = lp[torch.arange(batch, device=device), best, token]
            rank = (lp[torch.arange(batch, device=device), best] > chosen.unsqueeze(1)).sum(dim=1)
            trace[f"L{step}_rank"] = torch.where(has, rank, torch.full_like(rank, -1)).cpu().numpy()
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
        union_len = torch.cat([hyp_len, torch.where(take_eos, torch.full_like(top_tokens, cur_len),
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
        if cur_len == 2:
            l1_ok = (generated[:, 1:2] == target_rows[:, :1]).all(dim=1).view(batch, beam).any(dim=1)
            scores_view = beam_scores.view(batch, beam)
            l1_beam = torch.where((generated[:, 1:2] == target_rows[:, :1]).all(dim=1).view(batch, beam),
                                  scores_view, torch.full_like(scores_view, neg)).argmax(1)
            true_l2 = target[:, 1]
            present = (slot_tokens == true_l2.unsqueeze(1)).any(dim=1)
            pruned = l1_ok & ~present
            l2_pruned_no_inject = pruned.cpu()
            if bool(pruned.any()):
                rows_f = torch.nonzero(pruned, as_tuple=False).flatten()
                l2_lp = logprobs.view(batch, beam, vocab)[rows_f, l1_beam[rows_f], true_l2[rows_f]]
                forced_score = scores_view[rows_f, l1_beam[rows_f]] + l2_lp
                slot_tokens[rows_f, beam - 1] = true_l2[rows_f]
                slot_scores[rows_f, beam - 1] = forced_score
                slot_beams[rows_f, beam - 1] = l1_beam[rows_f]
                injected[rows_f] = True
        src = (example_rows + slot_beams).reshape(-1)
        generated = generated.index_select(0, src)
        generated[:, cur_len] = slot_tokens.reshape(-1)
        beam_scores = slot_scores.reshape(-1)
        past = tuple(tuple(t.index_select(0, src) for t in layer) for layer in past)
        cur_len += 1
        if cur_len <= 4:
            step = cur_len - 1
            if step <= 3:
                survived = ((generated[:, 1:step + 1] == target_rows[:, :step]).all(dim=1)
                            .view(batch, beam).any(dim=1))
                trace[f"L{step}_survived"] = survived.cpu().numpy()
    final_scores = beam_scores.view(batch, beam) / max_len
    union_scores = torch.cat([hyp_scores, final_scores], dim=1)
    best_scores, best_idx = torch.topk(union_scores, beam, dim=1)
    union_tokens = torch.cat([hyp_tokens, generated.view(batch, beam, max_len)], dim=1)
    union_len = torch.cat([hyp_len, torch.full((batch, beam), max_len, dtype=torch.long, device=device)], dim=1)
    out_tokens = torch.gather(union_tokens, 1, best_idx.unsqueeze(-1).expand(-1, -1, max_len))
    out_len = torch.gather(union_len, 1, best_idx)
    ar = torch.arange(batch, device=device).unsqueeze(1).expand(-1, beam)
    sl = torch.arange(beam, device=device).unsqueeze(0).expand(batch, -1)
    add_eos = out_len < max_len
    out_tokens[ar[add_eos], sl[add_eos], out_len[add_eos]] = eos_token_id
    matches = (out_tokens[:, :, 1:1 + n_digit] == target.unsqueeze(1)).all(dim=-1)
    in_final = matches.any(dim=1)
    return out_tokens, trace, l2_pruned_no_inject, injected


def main() -> int:
    device = torch.device("cuda:0")
    trainer = load_trainer()
    from gpu_selection import build_code_tables, select_items
    examples = __import__("pyarrow.parquet", fromlist=["x"]).read_table(
        REPO / "results/stage0_build_parquet_2018/test.parquet",
        columns=["user", "seen_history", "target"]).to_pylist()
    users = np.array([row["user"] for row in examples])
    anchors = np.array([int(row["seen_history"][-1]) if row["seen_history"] else -1
                        for row in examples])
    aux = np.load(REPO / "results/research/issue312/AUX_TABLE_312.npz")
    covered_anchors = set(np.unique(aux["pair_keys"] // N_ITEMS).tolist())
    rng = np.random.default_rng(SEED)
    report = {"schema": "genrec.issue321.replay/1", "rows": len(examples), "seed": SEED,
              "models": {}}
    for name, (arm, generation) in MODELS.items():
        gen = REPO / "results/stage3_T5Train" / generation
        final = json.loads((gen / "test_final.json").read_text())
        config = final["stage3_input_config"]
        config["dataset_path"] = str(REPO / "results/stage0_build_parquet_2018")
        ckpt = Path(final["best_checkpoint"]); sid_path = Path(final["sid_path"])
        dataset = trainer.GenRecDataset(
            dataset_path=str(REPO / "results/stage0_build_parquet_2018/test.parquet"),
            code_path=str(sid_path), mode="evaluation",
            codebook_size=config["codebook_size"], max_len=config["max_len"],
            PAD_TOKEN=config["pad_token_id"], n_user_tokens=config["n_user_tokens"])
        config["vocab_size"] = dataset.vocab_size
        config["eos_token_id"] = dataset.eos_token
        model = trainer.HG_Rec(config).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.eval()
        t5 = model.model
        collator = trainer.make_sample_collator(dataset, include_eval_metadata=True)
        loader = trainer.GenRecDataLoader(
            dataset, batch_size=512, shuffle=False, sample_collator=collator,
            max_token_seq_len=dataset.max_token_seq_len, include_seen=True,
            num_workers=0, pin_memory=True)
        code_keys, code_items = build_code_tables(dataset.code_to_item, dataset.max_sid_token, device)
        n_items = int(max(dataset.item_to_code.keys())) + 1
        fallback = torch.tensor(list(dataset.fallback_item_ids), dtype=torch.long, device=device)
        archived = [json.loads(line) for line in (gen / "predictions/rank0.jsonl").open() if line.strip()]
        archived_rank = np.array([row["target_rank"] if row["target_rank"] is not None else -1
                                  for row in archived], dtype=np.int64)
        orig_hit, forced_hit, l2_pruned, injected_all, l3_surv, ranks = [], [], [], [], [], []
        done = 0
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            target_tokens = batch["labels"][:, :dataset.n_digit]
            target_items = batch["target_item"].to(device)
            seen_items = batch["seen_item_ids"].to(device)
            seen_mask = batch["seen_mask"].to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out_tokens, trace, pruned, injected = search_force_l2(
                    t5, input_ids, attention_mask, target_tokens,
                    beam_size=20, n_digit=dataset.n_digit,
                    eos_token_id=t5.config.eos_token_id,
                    pad_token_id=t5.config.pad_token_id,
                    decoder_start_token_id=t5.config.decoder_start_token_id)
            selected, _ = select_items(
                out_tokens[:, :, 1:1 + dataset.n_digit], code_keys, code_items, n_items, 10,
                seen_items=seen_items, seen_mask=seen_mask, fallback=fallback,
                max_token=dataset.max_sid_token)
            hit = selected.eq(target_items.unsqueeze(1)).any(dim=1)
            rank = torch.where(hit, selected.eq(target_items.unsqueeze(1)).float().argmax(dim=1),
                               torch.full_like(target_items, -1))
            ranks.append(rank.cpu().numpy())
            orig = archived_rank[done:done + len(hit)]
            orig_hit.append((orig >= 0).astype(np.int64))
            forced_hit.append(hit.cpu().numpy().astype(np.int64))
            l2_pruned.append(pruned.numpy())
            injected_all.append(injected.numpy())
            l3_surv.append(trace["L3_survived"])
            done += int(len(hit))
        l2p = np.concatenate(l2_pruned).astype(bool)
        inj = np.concatenate(injected_all).astype(bool)
        o = np.concatenate(orig_hit)
        f = np.concatenate(forced_hit)
        covered = np.isin(anchors[:len(l2p)], list(covered_anchors))
        entry = {"arm": arm, "sid_sha256": final["sid_sha256"],
                 "rows": int(len(o)), "l2_pruned_rows": int(l2p.sum()),
                 "injected_rows": int(inj.sum()),
                 "orig_hits_on_pruned": int(o[l2p].sum()),
                 "forced_hits_on_pruned": int(f[l2p].sum()),
                 "orig_hit_rate": float(o.mean()), "forced_hit_rate": float(f.mean()),
                 "hit_rate_on_pruned_orig": float(o[l2p].mean()) if l2p.any() else None,
                 "hit_rate_on_pruned_forced": float(f[l2p].mean()) if l2p.any() else None,
                 "converted": int(((o == 0) & (f == 1) & l2p).sum()),
                 "lost": int(((o == 1) & (f == 0) & l2p).sum()),
                 "curvature_covered_pruned_share": float(covered[l2p].mean()) if l2p.any() else None,
                 "orig_on_covered": float(o[l2p & covered].mean()) if (l2p & covered).any() else None,
                 "forced_on_covered": float(f[l2p & covered].mean()) if (l2p & covered).any() else None}
        # user-paired bootstrap of the forced-vs-orig gain on the pruned subset
        user_index = {user: np.where(users == user)[0] for user in np.unique(users)}
        diff = f - o
        draws = []
        for _ in range(BOOTSTRAP):
            drawn = rng.choice(list(user_index), len(user_index), replace=True)
            idx = np.concatenate([user_index[u] for u in drawn])
            keep = idx[l2p[idx]]
            draws.append(float(diff[keep].mean()) if len(keep) else 0.0)
        entry["paired_gain_on_pruned"] = {"value": float(diff[l2p].mean()) if l2p.any() else None,
                                          "ci95": [float(np.quantile(draws, 0.025)),
                                                   float(np.quantile(draws, 0.975))]}
        entry["replay_rank_mismatches"] = int((np.concatenate(ranks) != archived_rank).sum())
        report["models"][name] = entry
        print(name, {k: v for k, v in entry.items() if k != "replay_rank_mismatches"}, flush=True)
        del model, t5
        torch.cuda.empty_cache()
    (OUT / "REPLAY_321.json").write_text(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
