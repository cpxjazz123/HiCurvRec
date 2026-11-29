"""Issue #320: replay the Stage3 decode recording the step-2 (L2) competing candidates."""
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
    "base": ("TIGER_2018_base_rq", "stage2_d53fd9d9f0424bf7aa96268ca69b4f39",
             "TIGER_2018_base_rq/logs/Amazon_2018_Instruments/Nov-29-2026_17-30-44"),
    "rq": ("TIGER_2018_rq", "stage2_efc25b9de1ce4b22aa1479fd507ae298",
           "TIGER_2018_rq/logs/Amazon_2018_Instruments/Nov-29-2026_16-13-18"),
    "beh2ad": ("TIGER_2018_beh_rq", "stage2_2ad97bf6f33e4fdc855d67efa98de7b5",
               "TIGER_2018_beh_rq/logs/Amazon_2018_Instruments/Nov-29-2026_18-06-33"),
    "behdcb": ("TIGER_2018_beh_rq", "stage2_dcb688995daf439fa1d4dbf6e7784253",
               "TIGER_2018_beh_rq/logs/Amazon_2018_Instruments/Nov-29-2026_19-23-18"),
    "rgeo": ("TIGER_2018_rgeo_rq", "stage2_c50035b661664f96aac6c2edfb6e0978",
             "TIGER_2018_rgeo_rq/logs/Amazon_2018_Instruments/Nov-29-2026_21-00-13"),
    "brM2": ("TIGER_2018_brM2_rq", "stage2_c9e24823fa7e492d9cfe6d2e12600734",
             "TIGER_2018_brM2_rq/logs/Amazon_2018_Instruments/Nov-30-2026_00-36-35"),
    "brLH": ("TIGER_2018_brLH_rq", "stage2_64407d56c4ee4e8c9c79146e3bc62115",
             "TIGER_2018_brLH_rq/logs/Amazon_2018_Instruments/Nov-30-2026_01-38-13"),
}
N_ITEMS = 9922
K = 20


def load_trainer():
    if str(STAGE3) not in sys.path:
        sys.path.insert(0, str(STAGE3))
    spec = importlib.util.spec_from_file_location("genrec_stage3_320", STAGE3 / "train_HG-Rec.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["genrec_stage3_320"] = module
    spec.loader.exec_module(module)
    return module


@torch.no_grad()
def search_with_candidates(t5, input_ids, attention_mask, target_tokens, *, beam_size, n_digit,
                           eos_token_id, pad_token_id, decoder_start_token_id, k=K):
    """The traced search + the top-k tokens at the L2 step given the true L1 beam."""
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
    candidates = torch.full((batch, k), -1, dtype=torch.long)
    l2_rank = torch.full((batch,), -1, dtype=torch.long)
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
        if cur_len == 2:
            prefix_ok = (generated[:, 1:2] == target_rows[:, :1]).all(dim=1).view(batch, beam)
            scores_view = beam_scores.view(batch, beam)
            best = torch.where(prefix_ok, scores_view, torch.full_like(scores_view, neg)).argmax(1)
            lp = logprobs.view(batch, beam, vocab)
            top = lp[torch.arange(batch, device=device), best].topk(k, dim=-1).indices
            candidates = top.cpu()
            chosen = lp[torch.arange(batch, device=device), best, target[:, 1]]
            l2_rank = (lp[torch.arange(batch, device=device), best] > chosen.unsqueeze(1)).sum(1).cpu()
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
    return candidates, l2_rank


def main() -> int:
    device = torch.device("cuda:0")
    trainer = load_trainer()
    all_out = {}
    for name, (arm, run_id, generation) in MODELS.items():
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
        all_candidates, all_ranks, all_targets = [], [], []
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            target_tokens = batch["labels"][:, :dataset.n_digit]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                candidates, l2_rank = search_with_candidates(
                    t5, input_ids, attention_mask, target_tokens,
                    beam_size=20, n_digit=dataset.n_digit,
                    eos_token_id=t5.config.eos_token_id,
                    pad_token_id=t5.config.pad_token_id,
                    decoder_start_token_id=t5.config.decoder_start_token_id)
            all_candidates.append(candidates.numpy())
            all_ranks.append(l2_rank.numpy())
            all_targets.append(target_tokens[:, 1].cpu().numpy())
        out = {"candidates": np.concatenate(all_candidates),
               "l2_rank": np.concatenate(all_ranks),
               "target_l2_token": np.concatenate(all_targets),
               "sid_sha256": final["sid_sha256"]}
        np.savez_compressed(OUT / f"CANDS_320_{name}.npz", **{k: v for k, v in out.items()
                                                              if k != "sid_sha256"})
        all_out[name] = {"sid_sha256": final["sid_sha256"],
                         "rows": int(len(out["l2_rank"])),
                         "l2_in_top20": float((out["l2_rank"] < K).mean()),
                         "l2_rank_median": float(np.median(out["l2_rank"]))}
        print(name, all_out[name], flush=True)
        del model, t5
        torch.cuda.empty_cache()
    (OUT / "REPLAY_320.json").write_text(json.dumps(all_out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
