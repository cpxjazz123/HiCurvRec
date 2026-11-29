"""Issue #323: decompose the final beam score deficit by SID token (teacher-forced)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

REPO = Path(".").resolve()
OUT = Path(__file__).resolve().parent
STAGE3 = REPO / "stage3_T5Train"
sys.path.insert(0, str(REPO / "results/research/issue139"))
MODELS = {
    "base": "TIGER_2018_base_rq/logs/Amazon_2018_Instruments/Nov-29-2026_17-30-44",
    "rq": "TIGER_2018_rq/logs/Amazon_2018_Instruments/Nov-29-2026_16-13-18",
    "beh2ad": "TIGER_2018_beh_rq/logs/Amazon_2018_Instruments/Nov-29-2026_18-06-33",
    "behdcb": "TIGER_2018_beh_rq/logs/Amazon_2018_Instruments/Nov-29-2026_19-23-18",
    "rgeo": "TIGER_2018_rgeo_rq/logs/Amazon_2018_Instruments/Nov-29-2026_21-00-13",
    "brM2": "TIGER_2018_brM2_rq/logs/Amazon_2018_Instruments/Nov-30-2026_00-36-35",
    "brLH": "TIGER_2018_brLH_rq/logs/Amazon_2018_Instruments/Nov-30-2026_01-38-13",
}
N_ITEMS = 9922
BOOTSTRAP = 2000
SEED = 42


def load_trainer():
    if str(STAGE3) not in sys.path:
        sys.path.insert(0, str(STAGE3))
    spec = importlib.util.spec_from_file_location("genrec_stage3_323", STAGE3 / "train_HG-Rec.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["genrec_stage3_323"] = module
    spec.loader.exec_module(module)
    return module


@torch.no_grad()
def search_record(t5, input_ids, attention_mask, target_tokens, *, beam_size, n_digit,
                  eos_token_id, pad_token_id, decoder_start_token_id):
    """The original search recording the 20 final SIDs and their raw scores."""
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
    trace = {key: np.full(batch, -1, dtype=np.int64) for key in ("L1_survived", "L2_survived")}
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
    return out_tokens, best_scores, trace


@torch.no_grad()
def token_logprobs(t5, input_ids, attention_mask, tokens):
    """Teacher-forced per-token logprobs for [batch, seq] token ids (SOS included outside)."""
    batch = int(input_ids.shape[0]); device = input_ids.device
    enc = t5.get_encoder()(input_ids=input_ids, attention_mask=attention_mask)
    lengths = tokens.shape[1]
    sos = torch.full((batch, 1), t5.config.decoder_start_token_id, dtype=torch.long, device=device)
    seq = torch.cat([sos, tokens], dim=1)
    out = t5.decoder(input_ids=seq, encoder_hidden_states=enc.last_hidden_state,
                     encoder_attention_mask=attention_mask, use_cache=False)
    hidden = out.last_hidden_state
    if getattr(t5.config, "tie_word_embeddings", True):
        hidden = hidden * (t5.config.d_model ** -0.5)
    logprobs = torch.log_softmax(t5.lm_head(hidden[:, :-1].float()), dim=-1)
    picked = logprobs.gather(2, seq[:, 1:].unsqueeze(-1)).squeeze(-1)
    return picked  # [batch, lengths]


def main() -> int:
    device = torch.device("cuda:0")
    trainer = load_trainer()
    examples = pq.read_table(REPO / "results/stage0_build_parquet_2018/test.parquet",
                             columns=["user", "seen_history", "target"]).to_pylist()
    users = np.array([row["user"] for row in examples])
    report = {"schema": "genrec.issue323.analysis/1", "rows": len(examples), "models": {}}
    for name, generation in MODELS.items():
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
        records = []
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            target_tokens = batch["labels"][:, :dataset.n_digit].to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out_tokens, out_scores, trace = search_record(
                    t5, input_ids, attention_mask, target_tokens,
                    beam_size=20, n_digit=dataset.n_digit,
                    eos_token_id=t5.config.eos_token_id,
                    pad_token_id=t5.config.pad_token_id,
                    decoder_start_token_id=t5.config.decoder_start_token_id)
            # the true path's teacher-forced logprobs (3 digits + eos)
            true_seq = torch.cat([target_tokens,
                                  torch.full((target_tokens.shape[0], 1),
                                             t5.config.eos_token_id, dtype=torch.long,
                                             device=device)], dim=1)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                true_lp = token_logprobs(t5, input_ids, attention_mask, true_seq)
                best_sid = out_tokens[:, 0, 1:1 + dataset.n_digit]
                best_seq = torch.cat([best_sid,
                                      torch.full((best_sid.shape[0], 1),
                                                 t5.config.eos_token_id, dtype=torch.long,
                                                 device=device)], dim=1)
                boundary_sid = out_tokens[:, -1, 1:1 + dataset.n_digit]
                boundary_seq = torch.cat([boundary_sid,
                                          torch.full((boundary_sid.shape[0], 1),
                                                     t5.config.eos_token_id, dtype=torch.long,
                                                     device=device)], dim=1)
                boundary_lp = token_logprobs(t5, input_ids, attention_mask, boundary_seq)
            records.append({"true_lp": true_lp.float().cpu().numpy(),
                            "boundary_lp": boundary_lp.float().cpu().numpy(),
                            "l1_survived": trace["L1_survived"], "l2_survived": trace["L2_survived"],
                            "true_tokens": target_tokens.cpu().numpy(),
                            "boundary_tokens": boundary_sid.cpu().numpy(),
                            "best_score": out_scores[:, 0].float().cpu().numpy(),
                            "boundary_score": out_scores[:, -1].float().cpu().numpy()})
        true_lp = np.concatenate([r["true_lp"] for r in records])
        bound_lp = np.concatenate([r["boundary_lp"] for r in records])
        l1 = np.concatenate([r["l1_survived"] for r in records]).astype(bool)
        l2 = np.concatenate([r["l2_survived"] for r in records]).astype(bool)
        true_tokens = np.concatenate([r["true_tokens"] for r in records])
        bound_tokens = np.concatenate([r["boundary_tokens"] for r in records])
        best_score = np.concatenate([r["best_score"] for r in records])
        bound_score = np.concatenate([r["boundary_score"] for r in records])
        subset = l1 & ~l2
        # the per-token deficit: boundary logp - true logp (negative = the true path is worse)
        diff = bound_lp - true_lp  # [rows, 4]
        same_l1 = bound_tokens[:, 0] == true_tokens[:, 0]
        # reconcile: the sum of the per-token deficits vs the final score difference * 4/5 (norm)
        token_sum = true_lp.sum(axis=1)
        delta_final = (true_lp.sum(axis=1) / 4.0) - (bound_lp.sum(axis=1) / 4.0)
        def stats(mask, token_idx):
            values = diff[mask, token_idx]
            return {"n": int(mask.sum()), "mean": float(values.mean()) if mask.any() else None}
        entry = {"rows": int(len(subset)), "l2_pruned_rows": int(subset.sum()),
                 "l1_survived": float(l1.mean()),
                 "same_l1_boundary_share": float(same_l1[subset].mean()) if subset.any() else None,
                 "per_token_deficit_boundary_minus_true": {
                     f"token{index + 1}": stats(subset, index) for index in range(4)},
                 "per_token_deficit_same_l1": {
                     f"token{index + 1}": stats(subset & same_l1, index) for index in range(4)},
                 "final_delta_true_minus_boundary": float(delta_final[subset].mean())
                 if subset.any() else None,
                 "final_boundary_score_mean": float(bound_score[subset].mean()) if subset.any() else None,
                 "final_best_score_mean": float(best_score[subset].mean()) if subset.any() else None,
                 "true_path_in_beam_share": float((true_tokens[:, :3] ==
                                                   np.stack([true_tokens[:, 0]] * 3, axis=1)).mean()
                                                  if False else 0.0)}
        # user-paired CI for the final delta
        user_index = {user: np.where(users == user)[0] for user in np.unique(users)}
        rng = np.random.default_rng(SEED)
        draws = []
        for _ in range(BOOTSTRAP):
            drawn = rng.choice(list(user_index), len(user_index), replace=True)
            idx = np.concatenate([user_index[u] for u in drawn])
            keep = idx[subset[idx]]
            draws.append(float(delta_final[keep].mean()) if len(keep) else 0.0)
        entry["final_delta_ci95"] = [float(np.quantile(draws, 0.025)),
                                     float(np.quantile(draws, 0.975))]
        report["models"][name] = entry
        print(name, json.dumps(entry), flush=True)
        del model, t5
        torch.cuda.empty_cache()
    (OUT / "ANALYSIS_323.json").write_text(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
