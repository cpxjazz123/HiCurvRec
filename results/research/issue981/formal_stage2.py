"""Issue #981: one formal 1000-epoch FlexCode Stage2 run (no source changes).

The locked config 3288fc carries the 80-epoch diagnostic budget. Issue #981
requires the formal budget to be 1000 epochs; all mechanism constants and the
config bytes stay frozen, and only the run-time budget is raised as the issue
explicitly instructs.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import torch

TREE = Path(__file__).resolve().parents[3] / "stage2_RQ-VAE" / "reproduce" / "TIGER_2018_flexcode_rq"
REPO = TREE.parents[2]
sys.path.insert(0, str(TREE))
import train_rqvae as trainer  # noqa: E402
from model.model import RQVAE  # noqa: E402
import diagnostics  # noqa: E402

trainer.EPOCHS = 1000
trainer.RESULT_DIR = REPO / "results" / "stage2_RQ-VAE" / "TIGER_2018_flexcode_rq"
trainer.OUTPUT_SID = trainer.RESULT_DIR / "sids_for_hgrec.npy"
trainer.OUTPUT_JSON = trainer.RESULT_DIR / "item_sids.json"
trainer.CHECKPOINT = trainer.RESULT_DIR / "rqvae_best.pth"
trainer.LOG_DIR = REPO / "stage2_RQ-VAE" / "TIGER_2018_flexcode_rq" / "logs"
trainer.METRICS_PATH = trainer.LOG_DIR / "training_metrics.jsonl"
trainer.EVAL_INTERVAL = 50


def main() -> None:
    trainer.main()
    sem_raw = trainer.load_semantic(); col_raw = trainer.load_collaborative()
    pop = torch.from_numpy(trainer.item_popularity()).float()
    ckpt = torch.load(trainer.CHECKPOINT, map_location="cpu", weights_only=False)
    st = ckpt["flexcode"]["input_stats"]
    sem = torch.from_numpy((sem_raw - np.asarray(st["semantic_mean"])) / np.asarray(st["semantic_std"])).float()
    col = torch.from_numpy((col_raw - np.asarray(st["collaborative_mean"])) / np.asarray(st["collaborative_std"])).float()
    model = RQVAE(trainer._tokenizer_config(), in_dim=sem.shape[1], col_dim=col.shape[1])
    model.load_state_dict(ckpt["state_dict"], strict=False); model.eval()
    with torch.no_grad():
        diag = diagnostics.all_diagnostics(model, sem, col, pop)
        tokens = model.get_indices(sem, col, pop).numpy().astype(np.int64)
        g, alpha = model.budget(pop)
    exported = np.load(trainer.OUTPUT_SID).astype(np.int64)[:, :3]
    differing = int((tokens != exported).any(axis=1).sum())
    g_np = g.detach().numpy(); split = np.floor(g_np * 3).clip(0, 3).astype(int)
    payload = {
        "stage2_budget_epochs": trainer.EPOCHS,
        "config_sha256": trainer.CONFIG.sha256,
        "checkpoint": str(trainer.CHECKPOINT.relative_to(REPO)),
        "checkpoint_sha256": __import__("hashlib").sha256(trainer.CHECKPOINT.read_bytes()).hexdigest(),
        "sid_sha256": __import__("hashlib").sha256(trainer.OUTPUT_JSON.read_bytes()).hexdigest(),
        "items": int(len(g_np)),
        "reload_differing_items": differing,
        "g": {"min": float(g_np.min()), "max": float(g_np.max()), "mean": float(g_np.mean()),
              "histogram": np.histogram(g_np, bins=10, range=(0.0, 1.0))[0].tolist(),
              "edges": [i / 10 for i in range(11)]},
        "budget": {"L_CF_counts": {str(k): int((split == k).sum()) for k in range(4)},
                   "L_SEM_counts": {str(3 - k): int((split == k).sum()) for k in range(4)},
                   "token_order": "CF prefix then SEM prefix"},
        "semantic": diag["semantic"], "collaborative": diag["collaborative"],
        "combined": diag["combined"],
    }
    (REPO / "results" / "research" / "issue981" / "formal_diagnostics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("items", "reload_differing_items", "g", "budget", "combined")}, indent=1))


if __name__ == "__main__":
    main()
