"""Diagnose the decode-trace rank mismatch without touching the frozen producer.

Runs the same replay with a different infer batch and reports where the archived
target_rank differs. Diagnostic only; writes no decode_trace.npz.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import torch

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
    archived = D.load_archived_predictions(GENERATION)
    archived_rank = np.array([row["target_rank"] if row["target_rank"] is not None else -1
                              for row in archived], dtype=np.int64)
    device = torch.device("cuda:0")
    trainer = D.load_trainer()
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
    rows, ranks, hits = [], [], []
    offset = 0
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
            if "global_row" in batch:
                rows.append(batch["global_row"].numpy())
            else:
                rows.append(np.arange(hit_any.numel()) + offset)
            offset += int(hit_any.numel())
            ranks.append(rank.cpu().numpy())
            hits.append(hit_any.cpu().numpy())
    order = np.argsort(np.concatenate(rows), kind="stable")
    rows = np.concatenate(rows)[order]
    ranks = np.concatenate(ranks)[order]
    hits = np.concatenate(hits)[order]
    archived = np.asarray(archived_rank)
    mismatch = ranks != archived
    print(json.dumps({
        "batch": BATCH,
        "rows": int(len(rows)),
        "mismatches": int(mismatch.sum()),
        "archived_hit_rate": float((archived >= 0).mean()),
        "replay_hit_rate": float((ranks >= 0).mean()),
        "mismatch_examples": [
            {"global_row": int(rows[i]), "archived": int(archived[i]), "replay": int(ranks[i])}
            for i in np.flatnonzero(mismatch)[:20]
        ],
        "archived_minus_one_hist": int(np.sum((archived == -1) & mismatch)),
        "both_nonnegative": int(np.sum((archived >= 0) & (ranks >= 0) & mismatch)),
    }, indent=1))


if __name__ == "__main__":
    main()
