"""Train the FlexCode dual-codebook tokenizer (Issue #980; no formal Stage2).

The frozen Stage2 recipe owns paths, batch size, seed and the export format.
This trainer implements the paper's tokenizer mechanism only: dual RQ-VAEs,
popularity-aware budget/MoE routing, CCA on decoded vectors, load balancing and
smoothness. There is no autoregressive branch (Stage3 owns ARG), and this Issue
runs 1-epoch / 50-100-epoch diagnostics only.
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from model import RQVAE
from train_config import load_train_config


def _repository_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if all((parent / m).is_dir() for m in ("stage2_RQ-VAE", "results", "stage1_GeneEmbedding")):
            return parent
    raise RuntimeError("cannot locate repository root above " + str(here))


REPO_ROOT = _repository_root()
ARM_NAME = "TIGER_2018_flexcode_rq"
RESULT_DIR = REPO_ROOT / "results" / "stage2_RQ-VAE" / ARM_NAME
EMBEDDING_FILE = REPO_ROOT / "stage1_GeneEmbedding" / "output_2018" / "sentence_t5.npy"
COLLAB_FILE = REPO_ROOT / "reprodce_data" / "code" / "LETTER" / "RQ-VAE" / "ckpt" / "Instruments-32d-sasrec.pt"
TRAIN_FILE = REPO_ROOT / "results" / "stage0_build_parquet_2018" / "train.parquet"
OUTPUT_SID = RESULT_DIR / "sids_for_hgrec.npy"
OUTPUT_JSON = RESULT_DIR / "item_sids.json"
CHECKPOINT = RESULT_DIR / "rqvae_best.pth"
LOG_DIR = REPO_ROOT / "stage2_RQ-VAE" / ARM_NAME / "logs"
METRICS_PATH = LOG_DIR / "training_metrics.jsonl"

CONFIG_FILE = Path(__file__).resolve().with_name("config") / "train_config.json"
CONFIG = load_train_config(CONFIG_FILE)
EPOCHS = CONFIG.EPOCHS
BATCH = CONFIG.BATCH_SIZE_PER_RANK
LR = CONFIG.LR
WEIGHT_DECAY = CONFIG.WEIGHT_DECAY
CODEBOOK_NUM = CONFIG.CODEBOOK_NUM
CODEBOOK_SIZE = CONFIG.CODEBOOK_SIZE
SEED = CONFIG.SEED
NUM_WORKERS = CONFIG.NUM_WORKERS
EVAL_INTERVAL = CONFIG.EVAL_INTERVAL
GRAD_CLIP = CONFIG.GRADIENT_CLIP_NORM

_metrics_truncated = False
_T0 = time.time()


def _record(event: str, **fields) -> None:
    global _metrics_truncated
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    rec = {"event": event, "timestamp": time.time(), "wall_time_s": round(time.time() - _T0, 3)}
    rec.update(fields)
    if not _metrics_truncated:
        METRICS_PATH.write_text("", encoding="utf-8")
        _metrics_truncated = True
    with METRICS_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("high")


def load_semantic(path: Path = EMBEDDING_FILE) -> np.ndarray:
    data = np.asarray(np.load(path), dtype="float32")
    if data.ndim != 2 or not np.isfinite(data).all():
        raise ValueError("bad semantic embeddings")
    return data


def load_collaborative(path: Path = COLLAB_FILE) -> np.ndarray:
    data = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(data, torch.Tensor):
        raise ValueError("collaborative embedding is not a tensor")
    data = data.detach().float().numpy()
    if data.ndim != 2 or not np.isfinite(data).all():
        raise ValueError("bad collaborative embeddings")
    return data


def item_popularity(path: Path = TRAIN_FILE) -> np.ndarray:
    frame = pd.read_parquet(path, columns=["history", "target"])
    counts = np.zeros(len(load_semantic()), dtype=np.float64)
    for history, target in zip(frame["history"].to_numpy(), frame["target"].to_numpy()):
        for item in (*list(history), int(target)):
            counts[int(item)] += 1.0
    return counts


def _tokenizer_config() -> SimpleNamespace:
    return SimpleNamespace(
        hidden_sizes=tuple(CONFIG.HIDDEN_SIZES), dropout=CONFIG.DROPOUT,
        codebook_num=CODEBOOK_NUM, codebook_dim=CONFIG.CODEBOOK_DIM,
        codebook_size=CODEBOOK_SIZE, vq_type=CONFIG.VQ_TYPE, beta=CONFIG.BETA,
        ema_decay=CONFIG.EMA_DECAY, sk_epsilon=CONFIG.SK_EPSILON, sk_iters=CONFIG.SK_ITERS,
        total_tokens=CONFIG.TOTAL_TOKENS, tau=CONFIG.TAU, tau_m=CONFIG.TAU_M,
        lambda_cca=CONFIG.LAMBDA_CCA, lambda_lb=CONFIG.LAMBDA_LB,
        lambda_smooth=CONFIG.LAMBDA_SMOOTH,
        gate_init_w=CONFIG.GATE_INIT_W, gate_init_b=CONFIG.GATE_INIT_B,
    )


def _groups(model) -> dict[str, list[nn.Parameter]]:
    def params(prefixes):
        return [p for n, p in model.named_parameters() if p.requires_grad and n.startswith(prefixes)]
    return {
        "reconstruction": params(("semantic.encoder", "semantic.norm", "semantic.decoder",
                                  "collaborative.encoder", "collaborative.norm", "collaborative.decoder")),
        "quantization": params(("semantic.rq", "collaborative.rq")),
        "cca": params(("cca_sem", "cca_col")),
        "router": params(("router", "gate_w", "gate_b")),
    }


def _grad_norm(loss, params) -> float:
    if not params or not loss.requires_grad:
        return 0.0
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    total = 0.0
    for grad in grads:
        if grad is not None:
            total += float(grad.detach().pow(2).sum())
    return math.sqrt(total)


def _extend_collisions(tokens: np.ndarray, sizes: list[int]) -> np.ndarray:
    groups: dict[tuple[int, ...], list[int]] = {}
    for item, row in enumerate(tokens.tolist()):
        groups.setdefault(tuple(int(v) for v in row), []).append(item)
    offsets = np.cumsum([0, *sizes])
    out = np.empty((len(tokens), tokens.shape[1] + 1), dtype=np.int64)
    for row, items in groups.items():
        for occurrence, item in enumerate(items):
            out[item, :-1] = row
            out[item, -1] = int(offsets[-1] + occurrence)
    return out


def main(scale_audit: dict | None = None) -> None:
    set_seed(SEED)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    sem_raw = load_semantic()
    col_raw = load_collaborative()
    if len(col_raw) != len(sem_raw):
        raise ValueError("semantic/collaborative item counts differ")
    sem_mean, sem_std = sem_raw.mean(0), sem_raw.std(0) + 1e-6
    col_mean, col_std = col_raw.mean(0), col_raw.std(0) + 1e-6
    sem_np = (sem_raw - sem_mean) / sem_std
    col_np = (col_raw - col_mean) / col_std
    pop_np = item_popularity()
    input_stats = {"semantic_mean": sem_mean.tolist(), "semantic_std": sem_std.tolist(),
                   "collaborative_mean": col_mean.tolist(), "collaborative_std": col_std.tolist()}
    sem = torch.from_numpy(sem_np).to(device)
    col = torch.from_numpy(col_np).to(device)
    pop = torch.from_numpy(pop_np).float().to(device)
    model = RQVAE(_tokenizer_config(), in_dim=sem.shape[1], col_dim=col.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = max(1, math.ceil(len(sem) / BATCH))
    total_steps = EPOCHS * steps_per_epoch
    # The paper discloses no schedule; the frozen Stage2 recipe uses a warmup
    # followed by decay.  A 10% warmup is required for the tiny 3-step-epoch
    # item batches: a constant 1e-3 collapses the codebooks on the first Adam
    # step (recorded in the Issue #980 report as an adaptation).
    warmup_steps = min(total_steps, max(50, int(0.1 * total_steps)))

    def lr_lambda(step: int) -> float:
        warm = min(1.0, float(step + 1) / warmup_steps)
        decay = max(0.2, 1.0 - 0.8 * float(step) / max(1, total_steps))
        return warm * decay

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    with torch.no_grad():
        model.semantic.rq.init_codebook(model.semantic.encode(sem), device)
        model.collaborative.rq.init_codebook(model.collaborative.encode(col), device)

    _record("train_start", config_sha256=CONFIG.sha256, config_path=CONFIG.path,
            epochs=EPOCHS, batch_size_per_rank=BATCH, world_size=1,
            total_batch_size=BATCH, lr=LR, weight_decay=WEIGHT_DECAY,
            optimizer="AdamW", scheduler="LambdaLR(warmup50+linear0.2)", warmup_steps=warmup_steps,
            per_batch_optimizer_step=True, steps_per_epoch=steps_per_epoch,
            total_steps=total_steps, seed=SEED, codebook_num=CODEBOOK_NUM,
            codebook_size=CODEBOOK_SIZE, codebook_dim=CONFIG.CODEBOOK_DIM,
            total_tokens=CONFIG.TOTAL_TOKENS, tau=CONFIG.TAU, tau_m=CONFIG.TAU_M,
            lambda_cca=CONFIG.LAMBDA_CCA, lambda_lb=CONFIG.LAMBDA_LB,
            lambda_smooth=CONFIG.LAMBDA_SMOOTH,
            collaboration_embedding=str(COLLAB_FILE.relative_to(REPO_ROOT)),
            collaboration_sha256=__import__("hashlib").sha256(COLLAB_FILE.read_bytes()).hexdigest(),
            router_features=["log1p(popularity)"])

    step = 0
    final_collision = float("inf")
    final_unique = 0
    last_terms: dict[str, float] = {}
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = torch.randperm(len(sem), device=device)
        epoch_t0 = time.time()
        running = 0.0
        for start in range(0, len(order), BATCH):
            index = order[start:start + BATCH]
            optimizer.zero_grad(set_to_none=True)
            loss, terms, (tok_sem, tok_col), _ = model.objective(sem[index], col[index], pop[index])
            if not torch.isfinite(loss):
                raise RuntimeError("FlexCode loss became non-finite at step %d" % step)
            if scale_audit is not None and epoch == 1:
                groups = _groups(model)
                total_norm = sum(_grad_norm(loss, params) for params in groups.values())
                shares = {name: (_grad_norm(loss, params) / total_norm if total_norm > 0 else 0.0)
                          for name, params in groups.items()}
                scale_audit.setdefault("batches", []).append({
                    "step": step,
                    "losses": {key: float(value.detach()) for key, value in terms.items()},
                    "grad_norm_share": shares,
                })
            loss.backward()
            if GRAD_CLIP > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            scheduler.step()
            running += float(loss.detach())
            last_terms = {key: float(value.detach()) for key, value in terms.items()}
            step += 1
        elapsed = round(time.time() - epoch_t0, 3)
        avg = running / steps_per_epoch
        model.eval()
        with torch.no_grad():
            tokens = model.get_indices(sem, col, pop).cpu().numpy().astype(np.int64)
        unique = int(len(np.unique(tokens, axis=0)))
        collision = 1.0 - unique / len(tokens)
        final_collision, final_unique = collision, unique
        if epoch % EVAL_INTERVAL == 0 or epoch == EPOCHS or epoch == 1:
            print(f"[FlexCode] epoch={epoch}/{EPOCHS} loss={avg:.6f} collision={collision:.6f}",
                  flush=True)
            _record("train", epoch=epoch, loss=avg, **last_terms, lr=optimizer.param_groups[0]["lr"],
                    epoch_time_s=elapsed, collision=collision, raw_unique=unique,
                    raw_total=len(tokens), steps=steps_per_epoch)
        else:
            _record("train", epoch=epoch, loss=avg, lr=optimizer.param_groups[0]["lr"],
                    epoch_time_s=elapsed, steps=steps_per_epoch)

    final_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    final_state.update({name: value.cpu() for name, value in model.semantic_aliases().items()})
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": final_state,
        "epoch": EPOCHS,
        "collision": final_collision,
        "selection": "final_epoch",
        "mechanism": "flexcode",
        "flexcode": {
            "total_tokens": CONFIG.TOTAL_TOKENS, "tau": CONFIG.TAU, "tau_m": CONFIG.TAU_M,
            "lambda_cca": CONFIG.LAMBDA_CCA, "lambda_lb": CONFIG.LAMBDA_LB,
            "lambda_smooth": CONFIG.LAMBDA_SMOOTH,
            "gate_init_w": CONFIG.GATE_INIT_W, "gate_init_b": CONFIG.GATE_INIT_B,
            "collaboration_embedding": str(COLLAB_FILE.relative_to(REPO_ROOT)),
            "input_stats": input_stats,
        },
    }, CHECKPOINT)
    _record("ckpt_saved", epoch=EPOCHS, path=str(CHECKPOINT), reason="final_epoch",
            collision=final_collision, raw_unique=final_unique)

    # Export on CPU after the checkpoint is written: the same exact ops on the
    # same device make the reload check bit-identical (GPU cdists near ties can
    # flip a handful of level-3 codes).
    model.cpu().eval()
    with torch.no_grad():
        tokens = model.get_indices(sem.cpu(), col.cpu(), pop.cpu()).numpy().astype(np.int64)
    sid = _extend_collisions(tokens, CODEBOOK_SIZE)
    if len(np.unique(sid, axis=0)) != len(sid):
        raise RuntimeError("SID extension failed to make item codes unique")
    OUTPUT_SID.parent.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT_SID, sid)
    OUTPUT_JSON.write_text(json.dumps({str(i): [int(v) for v in row]
                                       for i, row in enumerate(sid)}, indent=2), encoding="utf-8")
    _record("train_end", total_wall_time_s=round(time.time() - _T0, 3),
            final_collision=final_collision, checkpoint_selection="final_epoch",
            sid_shape=list(sid.shape), output_sid=str(OUTPUT_SID),
            output_json=str(OUTPUT_JSON), unique_after_extend=len(np.unique(sid, axis=0)))
    print(f"[FlexCode] exported raw_shape={tokens.shape} sid_shape={sid.shape} "
          f"unique={len(np.unique(sid, axis=0))} -> {OUTPUT_SID}", flush=True)


if __name__ == "__main__":
    main()
