"""Offline diagnostics for frozen TIGER_2018_base_rq codebook collapse (issue1210)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
TREE = ROOT / "stage2_RQ-VAE/baseline/TIGER_2018_base_rq"
RUN = ROOT / "results/stage2_RQ-VAE/_runs/stage2_44f3b441e874431c920aaeef9c9e64be/TIGER_2018_base_rq/result"
sys.path.insert(0, str(TREE))
from distances import build_distance  # noqa: E402
from model import RQVAE  # noqa: E402
from train_config import load_train_config  # noqa: E402
from train_rqvae import initialize_tiger_weights, set_seed  # noqa: E402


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


def _model(cfg, in_dim: int, device="cpu") -> RQVAE:
    tokenizer = SimpleNamespace(
        hidden_sizes=cfg.HIDDEN_SIZES,
        codebook_num=cfg.CODEBOOK_NUM,
        codebook_size=tuple(cfg.CODEBOOK_SIZE),
        codebook_dim=cfg.CODEBOOK_DIM,
        dropout=0.0,
        beta=cfg.BETA,
        vq_type=cfg.VQ_TYPE,
        ema_decay=cfg.EMA_DECAY,
        fix_code_embs=False,
        sk_epsilon=cfg.SK_EPSILON,
        sk_iters=cfg.SK_ITERS,
    )
    return RQVAE(tokenizer, in_dim=in_dim, distance=build_distance(cfg)).to(device)


def _layer_stats(model, embeddings: torch.Tensor) -> dict:
    model.eval()
    levels = []
    with torch.no_grad():
        encoded = model.encoder(embeddings)
        residual = encoded
        for index, layer in enumerate(model.rq.vq_layers):
            distances = layer._distances(residual)
            chosen = distances.argmin(dim=1)
            values = distances[torch.arange(len(residual)), chosen]
            counts = np.bincount(chosen.cpu().numpy(), minlength=layer.n_embed)
            code_norms = torch.linalg.vector_norm(layer.embed.weight, dim=1)
            level = _stats(counts)
            level.update({
                "layer": index + 1,
                "residual_norm_mean": float(residual.norm(dim=1).mean()),
                "residual_norm_min": float(residual.norm(dim=1).min()),
                "residual_norm_max": float(residual.norm(dim=1).max()),
                "code_norm_mean": float(code_norms.mean()),
                "code_norm_min": float(code_norms.min()),
                "code_norm_max": float(code_norms.max()),
                "chosen_distance_mean": float(values.mean()),
                "chosen_distance_max": float(values.max()),
                "nearest_distance_mean": float(distances.min(dim=1).values.mean()),
            })
            levels.append(level)
            residual = residual - layer.embed.weight[chosen]
    return {"layers": levels}


def main() -> int:
    cfg = load_train_config(TREE / "config/train_config.json")
    embeddings = np.asarray(
        np.load(ROOT / "stage1_GeneEmbedding/output_2018/sentence_t5.npy"), dtype="float32")
    train_ids = np.unique(pd.read_parquet(
        ROOT / "results/stage0_build_parquet_2018/train.parquet")["target"].to_numpy(dtype=np.int64))
    train_embeddings = torch.from_numpy(embeddings[train_ids])

    # Deterministic CPU proxy of the frozen trainer's seed-42 KMeans initialization.
    torch.set_num_threads(1)
    set_seed(cfg.SEED)
    init_model = _model(cfg, embeddings.shape[1])
    initialize_tiger_weights(init_model)
    init_model.init_codebook(train_embeddings)
    init_stats = _layer_stats(init_model, train_embeddings)

    checkpoint = torch.load(RUN / "rqvae_best.pth", map_location="cpu", weights_only=False)
    final_model = _model(cfg, embeddings.shape[1])
    final_model.load_state_dict(checkpoint["state_dict"])
    final_all = _layer_stats(final_model, torch.from_numpy(embeddings))
    final_train = _layer_stats(final_model, train_embeddings)

    payload = {
        "schema": "genrec.issue1210.baseline_diagnosis/1",
        "arm": "TIGER_2018_base_rq",
        "run_id": "stage2_44f3b441e874431c920aaeef9c9e64be",
        "config": dict(EPOCHS=cfg.EPOCHS, BATCH_SIZE_PER_RANK=cfg.BATCH_SIZE_PER_RANK,
                       LR=cfg.LR, CODEBOOK_NUM=cfg.CODEBOOK_NUM,
                       CODEBOOK_SIZE=list(cfg.CODEBOOK_SIZE), CODEBOOK_DIM=cfg.CODEBOOK_DIM,
                       SEED=cfg.SEED, VQ_TYPE=cfg.VQ_TYPE, BETA=cfg.BETA,
                       SK_EPSILON=cfg.SK_EPSILON, SK_ITERS=cfg.SK_ITERS),
        "hashes": {
            "config_sha256": _sha(TREE / "config/train_config.json"),
            "checkpoint_sha256": _sha(RUN / "rqvae_best.pth"),
            "sid_sha256": _sha(RUN / "item_sids.json"),
            "metrics_sha256": _sha(RUN / "logs/training_metrics.jsonl"),
        },
        "initialization_cpu_proxy": init_stats,
        "final_checkpoint_all_items": final_all,
        "final_checkpoint_train_items": final_train,
        "overall_collision": checkpoint.get("collision"),
        "epoch": checkpoint.get("epoch"),
        "notes": [
            "Baseline historical run logs overall raw collision at EVAL_INTERVAL but",
            "does not record per-layer occupancy per epoch; final per-layer occupancy is",
            "computed from the frozen checkpoint. Initialization occupancy is a deterministic",
            "CPU seed-42 KMeans proxy (same model/config/seed), documented as a proxy.",
        ],
    }
    out = Path(__file__).resolve().parent / "BASELINE_DIAGNOSIS.json"
    out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
