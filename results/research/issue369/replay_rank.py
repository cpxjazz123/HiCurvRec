"""Test whether DDP per-rank replay order reproduces the archived ranks.

Diagnostic only: replays each archived rank shard separately, in its own row order,
with the trainer's inference batch. Never writes decode_trace.npz.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import Subset

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "results/research/issue139"))
sys.path.insert(0, str(REPO / "stage3_T5Train"))
import decode_trace as D  # noqa: E402

GENERATION = REPO / "results/stage3_T5Train/TIGER_2018_hop2diff_rq/logs/Amazon_2018_Instruments/Dec-01-2026_12-46-06"
BATCH = 1024


def main() -> None:
    final = json.loads((GENERATION / "test_final.json").read_text())
    config = final["stage3_input_config"]
    checkpoint = Path(final["best_checkpoint"]).resolve()
    sid = Path(final["sid_path"]).resolve()
    trainer = D.load_trainer()
    dataset = trainer.GenRecDataset(
        dataset_path=str(REPO / "results/stage0_build_parquet_2018/test.parquet"),
        code_path=str(sid), mode="evaluation",
        codebook_size=config["codebook_size"], max_len=config["max_len"],
        PAD_TOKEN=config["pad_token_id"], n_user_tokens=config["n_user_tokens"])
    config["dataset_path"] = str(REPO / "results/stage0_build_parquet_2018")
    config["vocab_size"] = dataset.vocab_size
    config["eos_token_id"] = dataset.eos_token
    collator = trainer.make_sample_collator(dataset, include_eval_metadata=True)
    from gpu_selection import build_code_tables, select_items
    n_items = int(max(dataset.item_to_code.keys())) + 1
    report = {}
    for shard in sorted((GENERATION / "predictions").glob("rank*.jsonl")):
        rank_index = int(shard.stem.replace("rank", ""))
        device = torch.device(f"cuda:{rank_index}")
        model = trainer.HG_Rec(config).to(device)
        model.load_state_dict(torch.load(checkpoint, map_location=device))
        model.eval()
        t5 = model.model
        code_keys, code_items = build_code_tables(dataset.code_to_item, dataset.max_sid_token, device)
        fallback = torch.tensor(list(dataset.fallback_item_ids), dtype=torch.long, device=device)
        archived = [json.loads(line) for line in shard.open()]
        indices = [int(row["global_row"]) for row in archived]
        archived_rank = np.asarray(
            [row["target_rank"] if row["target_rank"] is not None else -1 for row in archived],
            dtype=np.int64)
        loader = trainer.GenRecDataLoader(
            Subset(dataset, indices), batch_size=BATCH, shuffle=False, sample_collator=collator,
            max_token_seq_len=dataset.max_token_seq_len, include_seen=True,
            num_workers=0, pin_memory=True)
        ranks = []
        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                target_tokens = batch["labels"][:, :dataset.n_digit]
                target_items = batch["target_item"].to(device)
                seen_items = batch["seen_item_ids"].to(device)
                seen_mask = batch["seen_mask"].to(device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out_tokens, trace, in_final, final_rank = D.traced_search(
                        t5, input_ids, attention_mask, target_tokens,
                        beam_size=20, n_digit=dataset.n_digit,
                        eos_token_id=t5.config.eos_token_id,
                        pad_token_id=t5.config.pad_token_id,
                        decoder_start_token_id=t5.config.decoder_start_token_id)
                selected, _ = select_items(
                    out_tokens[:, :, 1:1 + dataset.n_digit], code_keys, code_items, n_items, 10,
                    seen_items=seen_items, seen_mask=seen_mask, fallback=fallback,
                    max_token=dataset.max_sid_token)
                hit = selected.eq(target_items.unsqueeze(1))
                hit_any = hit.any(dim=1)
                rank = torch.where(hit_any, hit.float().argmax(dim=1),
                                   torch.full_like(target_items, -1))
                ranks.append(rank.cpu().numpy())
        ranks = np.concatenate(ranks)
        report[shard.name] = {"rows": int(len(ranks)), "device": str(device),
                              "mismatches": int((ranks != archived_rank).sum())}
        del model, t5
        torch.cuda.empty_cache()
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
