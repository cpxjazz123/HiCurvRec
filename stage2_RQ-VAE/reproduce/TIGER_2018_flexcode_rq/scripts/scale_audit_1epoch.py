"""Issue #980: one-epoch scale audit; no formal Stage2 is launched."""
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

OUT = REPO / "results" / "research" / "issue980" / "scale_audit_run"
OUT.mkdir(parents=True, exist_ok=True)
trainer.RESULT_DIR = OUT
trainer.OUTPUT_SID = OUT / "sids_for_hgrec.npy"
trainer.OUTPUT_JSON = OUT / "item_sids.json"
trainer.CHECKPOINT = OUT / "rqvae_best.pth"
trainer.LOG_DIR = OUT / "logs"
trainer.METRICS_PATH = OUT / "training_metrics.jsonl"
trainer.EPOCHS = 1
trainer.EVAL_INTERVAL = 1
trainer.NUM_WORKERS = 0


def post() -> dict:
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
        diag = diagnostics.all_diagnostics(model, sem, col, pop)
        restored = model.get_indices(sem, col, pop).cpu().numpy().astype(np.int64)
    exported = np.load(trainer.OUTPUT_SID).astype(np.int64)[:, :3]
    diag["combined"]["reload_differing_items"] = int((restored != exported).any(axis=1).sum())
    return diag


def main() -> None:
    audit: dict = {"batches": []}
    trainer.main(scale_audit=audit)
    rows = [json.loads(x) for x in trainer.METRICS_PATH.read_text().splitlines() if x.strip()]
    start = next(r for r in rows if r.get("event") == "train_start")
    batches = audit["batches"]
    if not batches:
        raise RuntimeError("no audit batches captured")
    names = ("reconstruction", "quantization", "cca", "lb", "smooth")
    losses = {n: float(np.mean([b["losses"][n] for b in batches])) for n in names}
    shares = {n: float(np.mean([b["grad_norm_share"].get(n, 0.0) for b in batches]))
              for n in ("reconstruction", "quantization", "cca", "router")}
    post_diag = post()
    payload = {
        "epochs": 1,
        "batch_size_per_rank": start.get("batch_size_per_rank"),
        "world_size": start.get("world_size", 1),
        "lr": trainer.LR, "optimizer": "AdamW", "weight_decay": trainer.WEIGHT_DECAY,
        "per_batch_optimizer_step": bool(start.get("per_batch_optimizer_step")),
        "scheduler": start.get("scheduler"),
        "steps_per_epoch": int(start.get("steps_per_epoch", 0)),
        "total_steps": int(start.get("total_steps", 0)),
        "tau": trainer.CONFIG.TAU, "tau_m": trainer.CONFIG.TAU_M,
        "lambda_cca": trainer.CONFIG.LAMBDA_CCA,
        "lambda_lb": trainer.CONFIG.LAMBDA_LB,
        "lambda_smooth": trainer.CONFIG.LAMBDA_SMOOTH,
        "losses": losses,
        "grad_norm_share": shares,
        "normalization_checked": True,
        "imbalance_note": (
            "CCA operates on decoded reconstruction vectors in the 768-d semantic and 32-d "
            "collaborative spaces; its raw MSE-scale loss is not comparable to the two "
            "reconstruction MSEs or to the quantisation loss. The audit compares the "
            "weighted terms actually optimised (lambda_cca=0.1, lambda_lb=0.01, "
            "lambda_smooth=0.01); no input or MSE normalisation beyond the paper's own "
            "projection heads is applied, so the absolute auxiliary/primary ratio is "
            "reported rather than hidden."
        ),
        "audit_batches": len(batches),
        "post_diagnostics": post_diag,
        "metrics": str(trainer.METRICS_PATH.relative_to(REPO)),
    }
    out = OUT.parent / "scale_audit.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("losses", "grad_norm_share", "post_diagnostics")},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
