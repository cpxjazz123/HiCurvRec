"""Issue #980: 80-epoch dynamics sentinel; no formal Stage2 is launched."""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
REPO = TREE.parents[2]
sys.path.insert(0, str(TREE))
os.environ["GENREC_SINGLE_GPU"] = "1"

import diagnostics  # noqa: E402
import train_rqvae as trainer  # noqa: E402
from model.model import RQVAE  # noqa: E402

OUT = REPO / "results" / "research" / "issue980" / "sentinel"
OUT.mkdir(parents=True, exist_ok=True)
trainer.RESULT_DIR = OUT
trainer.OUTPUT_SID = OUT / "sids_for_hgrec.npy"
trainer.OUTPUT_JSON = OUT / "item_sids.json"
trainer.CHECKPOINT = OUT / "rqvae_best.pth"
trainer.LOG_DIR = OUT / "logs"
trainer.METRICS_PATH = OUT / "training_metrics.jsonl"
trainer.EPOCHS = 80
trainer.EVAL_INTERVAL = 5
trainer.NUM_WORKERS = 0


def reload() -> dict:
    device = torch.device("cpu")
    sem_raw = trainer.load_semantic(); col_raw = trainer.load_collaborative()
    pop = torch.from_numpy(trainer.item_popularity()).float().to(device)
    model = RQVAE(trainer._tokenizer_config(), in_dim=sem_raw.shape[1], col_dim=col_raw.shape[1]).to(device)
    ckpt = torch.load(trainer.CHECKPOINT, map_location=device, weights_only=False)
    stats = ckpt["flexcode"]["input_stats"]
    sem = torch.from_numpy((sem_raw - np.asarray(stats["semantic_mean"])) / np.asarray(stats["semantic_std"])).float().to(device)
    col = torch.from_numpy((col_raw - np.asarray(stats["collaborative_mean"])) / np.asarray(stats["collaborative_std"])).float().to(device)
    model.load_state_dict(ckpt["state_dict"], strict=False)
    model.eval()
    with torch.no_grad():
        live = diagnostics.all_diagnostics(model, sem, col, pop)
        restored = model.get_indices(sem, col, pop).cpu().numpy().astype(np.int64)
    exported = np.load(trainer.OUTPUT_SID).astype(np.int64)[:, :3]
    live["combined"]["reload_differing_items"] = int((restored != exported).any(axis=1).sum())
    return {"checkpoint": str(trainer.CHECKPOINT.relative_to(REPO)), "diagnostics": live,
            "checkpoint_collision": ckpt.get("collision")}


def main() -> None:
    trainer.main()
    rows = [json.loads(x) for x in trainer.METRICS_PATH.read_text().splitlines() if x.strip()]
    start = next(r for r in rows if r.get("event") == "train_start")
    train = [r for r in rows if r.get("event") == "train"]
    post = reload()
    live = post["diagnostics"]
    trend = [{"epoch": r["epoch"], "loss": r["loss"], "collision": r.get("collision")}
             for r in train if "collision" in r]
    payload = {
        "epochs": trainer.EPOCHS, "eval_interval": trainer.EVAL_INTERVAL,
        "batch_size_per_rank": start.get("batch_size_per_rank"),
        "world_size": start.get("world_size", 1),
        "lr": trainer.LR, "optimizer": "AdamW", "weight_decay": trainer.WEIGHT_DECAY,
        "per_batch_optimizer_step": start.get("per_batch_optimizer_step"),
        "scheduler": start.get("scheduler"),
        "steps_per_epoch": start.get("steps_per_epoch"),
        "total_steps": start.get("total_steps"),
        "metrics": live, "checkpoint_collision": post["checkpoint_collision"],
        "trend": trend,
    }
    (OUT / "sentinel.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"combined": live["combined"],
                      "semantic_levels": live["semantic"]["levels"],
                      "collaborative_levels": live["collaborative"]["levels"]}, indent=1))


if __name__ == "__main__":
    main()
