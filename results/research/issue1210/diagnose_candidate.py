"""Offline diagnostics for accepted issue1210 candidate (no retraining)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_base_cbkrevive_rq"
RUN = (ROOT / "results/stage2_RQ-VAE/_runs/"
       "stage2_743726368eee4d12ae8b91ad04f1c965/TIGER_2018_base_cbkrevive_rq/result")
sys.path.insert(0, str(TREE))
from distances import build_distance  # noqa: E402
from model import RQVAE  # noqa: E402
from train_config import load_train_config  # noqa: E402


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stats(counts: np.ndarray) -> dict:
    total = int(counts.sum())
    used = int((counts > 0).sum())
    p = counts[counts > 0] / max(total, 1)
    return {
        "capacity": int(len(counts)),
        "used": used,
        "dead": int(len(counts) - used),
        "utilization": used / len(counts),
        "entropy_bits": float(-(p * np.log2(p)).sum()),
        "max_bucket": int(counts.max()),
        "max_bucket_fraction": float(counts.max() / max(total, 1)),
    }


def _load_model():
    cfg = load_train_config(TREE / "config/train_config.json")
    tokenizer = SimpleNamespace(
        hidden_sizes=cfg.HIDDEN_SIZES, codebook_num=cfg.CODEBOOK_NUM,
        codebook_size=tuple(cfg.CODEBOOK_SIZE), codebook_dim=cfg.CODEBOOK_DIM,
        dropout=0.0, beta=cfg.BETA, vq_type=cfg.VQ_TYPE,
        ema_decay=cfg.EMA_DECAY, fix_code_embs=False,
        sk_epsilon=cfg.SK_EPSILON, sk_iters=cfg.SK_ITERS,
    )
    model = RQVAE(tokenizer, in_dim=768, distance=build_distance(cfg))
    checkpoint = torch.load(RUN / "rqvae_best.pth", map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, cfg, checkpoint


def main() -> int:
    model, cfg, checkpoint = _load_model()
    embeddings = np.asarray(
        np.load(ROOT / "stage1_GeneEmbedding/output_2018/sentence_t5.npy"),
        dtype="float32")
    x = torch.from_numpy(embeddings)
    levels = []
    with torch.no_grad():
        encoded = model.encoder(x)
        residual = encoded
        for index, layer in enumerate(model.rq.vq_layers):
            distances = layer._distances(residual)
            chosen = distances.argmin(dim=1)
            values = distances[torch.arange(len(residual)), chosen]
            counts = np.bincount(chosen.cpu().numpy(), minlength=layer.n_embed)
            norms = torch.linalg.vector_norm(layer.embed.weight, dim=1)
            level = _stats(counts)
            level.update({
                "layer": index + 1,
                "residual_norm_mean": float(residual.norm(dim=1).mean()),
                "residual_norm_min": float(residual.norm(dim=1).min()),
                "residual_norm_max": float(residual.norm(dim=1).max()),
                "code_norm_mean": float(norms.mean()),
                "code_norm_min": float(norms.min()),
                "code_norm_max": float(norms.max()),
                "chosen_distance_mean": float(values.mean()),
                "chosen_distance_max": float(values.max()),
            })
            levels.append(level)
            residual = residual - layer.embed.weight[chosen]

    metrics_path = RUN / "logs/training_metrics.jsonl"
    revivals, evals, init = [], [], None
    with metrics_path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record.get("event") == "codebook_init":
                init = {k: record.get(k) for k in ("layer_used", "layer_dead",
                                                   "layer_utilization", "layer_entropy_bits",
                                                   "layer_max_bucket_fraction")}
            elif record.get("event") == "codebook_revival":
                revivals.append({
                    "epoch": record["epoch"],
                    "layers": [{k: item[k] for k in ("layer", "before_used", "dead_before",
                                                     "revived", "after_used")}
                               for item in record["levels"]],
                })
            elif record.get("event") == "train" and "layer_used" in record:
                evals.append({
                    "epoch": record["epoch"], "loss": record.get("loss"),
                    "recon": record.get("recon"), "collision": record.get("collision"),
                    "layer_used": record["layer_used"],
                    "layer_entropy_bits": record.get("layer_entropy_bits"),
                    "layer_max_bucket_fraction": record.get("layer_max_bucket_fraction"),
                })

    payload = {
        "schema": "genrec.issue1210.candidate_diagnosis/1",
        "arm": "TIGER_2018_base_cbkrevive_rq",
        "run_id": "stage2_743726368eee4d12ae8b91ad04f1c965",
        "config": dict(EPOCHS=cfg.EPOCHS, BATCH_SIZE_PER_RANK=cfg.BATCH_SIZE_PER_RANK,
                       LR=cfg.LR, CODEBOOK_NUM=cfg.CODEBOOK_NUM,
                       CODEBOOK_SIZE=list(cfg.CODEBOOK_SIZE), CODEBOOK_DIM=cfg.CODEBOOK_DIM,
                       SEED=cfg.SEED, VQ_TYPE=cfg.VQ_TYPE, BETA=cfg.BETA),
        "hashes": {
            "config_sha256": _sha(TREE / "config/train_config.json"),
            "train_rqvae_sha256": _sha(TREE / "train_rqvae.py"),
            "model_sha256": _sha(TREE / "model/model.py"),
            "checkpoint_sha256": _sha(RUN / "rqvae_best.pth"),
            "sid_sha256": _sha(RUN / "item_sids.json"),
            "metrics_sha256": _sha(metrics_path),
        },
        "epoch": checkpoint.get("epoch"),
        "overall_collision_checkpoint_meta": checkpoint.get("collision"),
        "initial_occupancy": init,
        "final_occupancy_all_items": levels,
        "evaluation_curve": evals,
        "revival_curve": revivals,
    }
    out = Path(__file__).resolve().parent / "CANDIDATE_DIAGNOSIS.json"
    out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"hashes": payload["hashes"],
                      "initial": init,
                      "final": [{k: row[k] for k in ("layer", "used", "capacity", "utilization",
                                                     "entropy_bits", "max_bucket", "max_bucket_fraction",
                                                     "code_norm_mean", "residual_norm_mean",
                                                     "chosen_distance_mean")}
                                for row in levels]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
