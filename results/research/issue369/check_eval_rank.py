"""Check whether the trainer's own evaluate() reproduces archived rank1 predictions."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import Subset

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "stage3_T5Train"))
import importlib.util

spec = importlib.util.spec_from_file_location("hgrec_eval_check", REPO / "stage3_T5Train/train_HG-Rec.py")
trainer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trainer)

GEN = REPO / "results/stage3_T5Train/TIGER_2018_hop2diff_rq/logs/Amazon_2018_Instruments/Dec-01-2026_12-46-06"


def main() -> None:
    final = json.loads((GEN / "test_final.json").read_text())
    config = final["stage3_input_config"]
    checkpoint = Path(final["best_checkpoint"])
    sid = Path(final["sid_path"])
    device = torch.device("cuda:0")
    dataset = trainer.GenRecDataset(
        dataset_path=str(REPO / "results/stage0_build_parquet_2018/test.parquet"),
        code_path=str(sid), mode="evaluation", codebook_size=config["codebook_size"],
        max_len=config["max_len"], PAD_TOKEN=config["pad_token_id"],
        n_user_tokens=config["n_user_tokens"])
    config["dataset_path"] = str(REPO / "results/stage0_build_parquet_2018")
    config["vocab_size"] = dataset.vocab_size
    config["eos_token_id"] = dataset.eos_token
    model = trainer.HG_Rec(config).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()
    archived = [json.loads(line) for line in (GEN / "predictions/rank1.jsonl").open()]
    indices = [int(row["global_row"]) for row in archived]
    archived_rank = np.asarray([r["target_rank"] if r["target_rank"] is not None else -1 for r in archived])
    loader = trainer.GenRecDataLoader(
        Subset(dataset, indices), batch_size=config["infer_size"], shuffle=False,
        sample_collator=trainer.make_sample_collator(dataset, include_eval_metadata=True),
        max_token_seq_len=dataset.max_token_seq_len, include_seen=True, num_workers=0,
        pin_memory=True)
    out = Path(__file__).resolve().parent / "diag_rank1_predictions.jsonl"
    trainer.evaluate(model, loader, dataset, config["topk_list"], config["beam_size"], device,
                     exclude_history=config["exclude_history"], use_bf16=config["bf16"],
                     sid_dump_path=out, sid_dump_rank=1, sid_dump_world=4)
    replay = [json.loads(line) for line in out.open()]
    replay_rank = np.asarray([r["target_rank"] if r["target_rank"] is not None else -1 for r in replay])
    print(json.dumps({"rows": len(replay), "mismatches": int((replay_rank != archived_rank).sum()),
                      "archived_hits": int((archived_rank >= 0).sum()),
                      "replay_hits": int((replay_rank >= 0).sum())}, indent=1))


if __name__ == "__main__":
    main()
