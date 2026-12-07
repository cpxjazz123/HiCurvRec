"""Train RecBole3.0's TIGER RQ-VAE (4 卡 DDP) and export HG-Rec-compatible SIDs.

2026-09-22 改造 (CLAUDE.md §1 + §3):
- 参数全部硬编码为模块常量 (禁 argparse/CLI flag)
- 加 _launch_via_torchrun 自动 fork 4 卡 DDP (nproc=4, master_port=50202, 避免与 stage3 的 50201 冲突)
- 加全程 metrics JSONL 收集器 (每个 train/eval/ckpt_saved/train_end 一行)
- 输出路径硬编码到 results/stage2_RQ-VAE/TIGER_RQ-VAE/

2026-10-01 改造 (CLAUDE.md §2):
- 删除 PATIENCE / stale 计数与 early-stop 分支, 固定跑满 EPOCHS
- checkpoint 只在训练结束时保存一次 (final_epoch); 不再按 collision 最优
  覆盖, 中途评估仅记录, Stage3 只接受训练终点权重
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import hashlib

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset, DistributedSampler
from tqdm import tqdm

from distances import build_distance
from losses import build_loss
from model import RQVAE
from train_config import load_train_config


# === 路径常量（无绝对路径；由文件自身向上找仓库标记推导）===
# Stage0 emits user-event parquet directly into results/stage0_build_parquet/.
def _repository_root() -> Path:
    """The repository root, found by walking up to the stage2_RQ-VAE directory.

    No absolute path and no parent counting: this file is built in the round
    workspace and copied into stage2_RQ-VAE/ before it trains, so the number of
    parents differs between the two locations while the marker does not.
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        # All three markers: an immutable snapshot lives under
        # ``results/stage2_RQ-VAE/_runs/...``, where <repo>/results also has a
        # ``stage2_RQ-VAE`` child -- the single-marker walk stops one level too early.
        if (all((parent / marker).is_dir()
                for marker in ("stage2_RQ-VAE", "results", "stage1_GeneEmbedding"))
                and (parent / "stage2_RQ-VAE" / "baseline").is_dir()):
            return parent
    raise RuntimeError("cannot locate the repository root above " + str(here))


REPO_ROOT = _repository_root()
# The arm name is this tree's promoted name; a candidate copy changes only this line.
ARM_NAME = "TIGER_2018_guided_rq"
RESULT_DIR = REPO_ROOT / "results" / "stage2_RQ-VAE" / ARM_NAME

EMBEDDING_FILE = REPO_ROOT / "stage1_GeneEmbedding" / "output_2018" / "sentence_t5.npy"
TRAIN_FILE     = REPO_ROOT / "results" / "stage0_build_parquet_2018" / "train.parquet"
OUTPUT_SID     = RESULT_DIR / "sids_for_hgrec.npy"
OUTPUT_JSON    = RESULT_DIR / "item_sids.json"
CHECKPOINT     = RESULT_DIR / "rqvae_best.pth"
LOG_DIR        = REPO_ROOT / "stage2_RQ-VAE" / ARM_NAME / "logs"
METRICS_PATH   = LOG_DIR / "training_metrics.jsonl"


# === 超参来自 config/train_config.json（严格校验：缺键/多键/类型/范围）===
# 一个 JSON 文件、严格校验：缺键/多键/类型错/越界都在碰 GPU 之前 ConfigError。
# 路径与 ARM_NAME 不在配置里 —— 它们归框架 (CLAUDE.md 19b0/67)。
CONFIG_FILE = Path(__file__).resolve().with_name("config") / "train_config.json"
CONFIG = load_train_config(CONFIG_FILE)
# 损失与距离都由注册表给出；训练文件只负责导入并把它们接到模型上。
CRITERION = build_loss(CONFIG)
DISTANCE = build_distance(CONFIG)

EPOCHS              = CONFIG.EPOCHS
BATCH_SIZE_PER_RANK = CONFIG.BATCH_SIZE_PER_RANK     # 每卡 batch, 总 batch = 每卡 * world_size
LR                  = CONFIG.LR
WEIGHT_DECAY        = CONFIG.WEIGHT_DECAY
HIDDEN_SIZES        = CONFIG.HIDDEN_SIZES
CODEBOOK_NUM        = CONFIG.CODEBOOK_NUM
CODEBOOK_SIZE       = CONFIG.CODEBOOK_SIZE
CODEBOOK_DIM        = CONFIG.CODEBOOK_DIM
BETA                = CONFIG.BETA
VQ_TYPE             = CONFIG.VQ_TYPE
EMA_DECAY           = CONFIG.EMA_DECAY
SK_EPSILON          = CONFIG.SK_EPSILON
SK_ITERS            = CONFIG.SK_ITERS
PCA_DIM             = CONFIG.PCA_DIM
XAVIER_INIT         = CONFIG.XAVIER_INIT
WARMUP_EPOCHS       = CONFIG.WARMUP_EPOCHS
GRADIENT_CLIP_NORM  = CONFIG.GRADIENT_CLIP_NORM
OPTIMIZER           = CONFIG.OPTIMIZER
SEED                = CONFIG.SEED
NUM_WORKERS         = CONFIG.NUM_WORKERS
EVAL_INTERVAL       = CONFIG.EVAL_INTERVAL
# CLAUDE.md §2: Stage2 不设任何 early-stop — 固定跑满 EPOCHS,
# 候选是否采用完全交由下游 stage3 test_R@10 裁决.
# 保留 best-collision checkpoint 仅作为导出用的最后一次快照.

# === Issue #871: per-batch updates and guided-level audit ===
# The paper does not disclose the tokenizer batch/lr/optimizer; the framework
# keeps its frozen values.  The scheduler now steps per mini-batch, so its
# 1000-epoch horizon and the actual steps_per_epoch agree.
AUDIT_TERMS = ("reconstruction", "quantization")
CORE_MODULE_PREFIXES = ("encoder.", "rq.", "decoder.")
SCALE_AUDIT_BATCHES = 5


# === DDP launcher 配置 (与 stage3 不同 master_port 避免冲突) ===
_LAUNCHER = {
    # torchrun lives next to the interpreter that runs this file: no absolute
    # path, and the same interpreter the project pins in CLAUDE.md §2.
    "torchrun":    str(Path(sys.executable).with_name("torchrun")),
    "script":      os.path.abspath(__file__),
    "nproc":       4,
    "master_port": 50202,
    "log":         str(LOG_DIR / "train_migrated.log"),
    "visible_dev": "0,1,2,3",
}


# === 2026-09-22: 全程训练 metrics JSONL 收集器 (rank 0 only) ===
_metrics_lock = threading.Lock()
_T0 = time.time()
# Truncate-on-train_start: every fresh run starts with an empty metrics file
# so a single ``training_metrics.jsonl`` always represents exactly one run
# (no leftover rows from a prior failed attempt).
_metrics_truncated = False
def _record(rank, event, **fields):
    if rank != 0:
        return
    rec = {"event": event, "timestamp": time.time(), "wall_time_s": round(time.time() - _T0, 3)}
    rec.update(fields)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    global _metrics_truncated
    with _metrics_lock:
        # Truncate only the very first time we append — that keeps the
        # file scoped to this run while still letting multiple ``_record``
        # calls in the same epoch run in append mode (cheap).
        if not _metrics_truncated:
            open(METRICS_PATH, "w", encoding="utf-8").close()
            _metrics_truncated = True
        with open(METRICS_PATH, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_float32_matmul_precision("high")


def load_embeddings(path: Path) -> np.ndarray:
    """Load an (N, D) item-embedding matrix.

    Accepts either:
    - a Parquet frame with an ``embedding`` column of per-row arrays
      (the historical RecBole3.0 ``item_emb.parquet`` convention), or
    - an ``*.npy`` file containing an ``(N, D)`` ``float32`` array
      (stage1's ``sentence_t5.npy`` output).
    """
    suffix = path.suffix.lower()
    if suffix == ".npy":
        embeddings = np.asarray(np.load(path), dtype="float32")
    elif suffix in {".parquet", ".pq"}:
        frame = pd.read_parquet(path)
        if "embedding" not in frame:
            raise ValueError(f"Embedding file must contain an embedding column: {path}")
        embeddings = np.stack(frame["embedding"].to_numpy()).astype("float32", copy=False)
    else:
        raise ValueError(f"Unsupported embedding file suffix: {path}")
    if embeddings.ndim != 2 or not np.isfinite(embeddings).all():
        raise ValueError(f"Invalid embedding matrix: shape={embeddings.shape}")
    return embeddings


def maybe_apply_pca(embeddings: np.ndarray, pca_dim: int, seed: int) -> np.ndarray:
    if pca_dim <= 0:
        return embeddings
    if pca_dim >= embeddings.shape[1]:
        raise ValueError(f"--pca_dim must be smaller than input dimension {embeddings.shape[1]}")
    from sklearn.decomposition import PCA

    reduced = PCA(n_components=pca_dim, whiten=True, random_state=seed).fit_transform(embeddings)
    return reduced.astype("float32", copy=False)


def initialize_tiger_weights(model: RQVAE) -> None:
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)


def _extend_collisions(tokens: np.ndarray, codebook_sizes: list[int]) -> np.ndarray:
    """Match RecBole3.0's extend path with one fixed extra SID level."""
    if tokens.ndim != 2 or tokens.shape[1] != len(codebook_sizes):
        raise ValueError(f"Token shape {tokens.shape} disagrees with codebook sizes {codebook_sizes}")
    groups: dict[tuple[int, ...], list[int]] = {}
    for item_id, row in enumerate(tokens.tolist()):
        groups.setdefault(tuple(int(value) for value in row), []).append(item_id)
    offsets = np.cumsum([0, *codebook_sizes], dtype=np.int64)
    result = np.empty((len(tokens), tokens.shape[1] + 1), dtype=np.int64)
    for row, item_ids in groups.items():
        for occurrence, item_id in enumerate(item_ids):
            result[item_id, :-1] = np.asarray(row, dtype=np.int64)
            result[item_id, -1] = int(offsets[-1] + occurrence)
    return result


def _tokenizer_config() -> SimpleNamespace:
    sizes = list(CODEBOOK_SIZE)
    if len(sizes) == 1:
        sizes *= CODEBOOK_NUM
    if len(sizes) != CODEBOOK_NUM:
        raise ValueError("CODEBOOK_SIZE must contain one size or one size per codebook level")
    return SimpleNamespace(
        hidden_sizes=HIDDEN_SIZES,
        codebook_num=CODEBOOK_NUM,
        codebook_size=tuple(sizes),
        codebook_dim=CODEBOOK_DIM,
        dropout=0.0,
        beta=BETA,
        vq_type=VQ_TYPE,
        ema_decay=EMA_DECAY,
        fix_code_embs=False,
        sk_epsilon=SK_EPSILON,
        sk_iters=SK_ITERS,
    )


def _named_parameters(model: nn.Module, prefixes: tuple[str, ...]) -> list[nn.Parameter]:
    raw = model.module if isinstance(model, DDP) else model
    return [parameter for name, parameter in raw.named_parameters()
            if parameter.requires_grad and name.startswith(prefixes)]


def _gradient_norm(loss: torch.Tensor, parameters: list[nn.Parameter]) -> float:
    grads = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    total = 0.0
    for grad in grads:
        if grad is not None:
            total += float(grad.detach().pow(2).sum())
    return math.sqrt(total)


def train_epoch(
    model: nn.Module,
    loader,
    criterion,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    scheduler,
    grad_clip: float,
    audit: dict | None = None,
    audit_batches: int = SCALE_AUDIT_BATCHES,
) -> dict[str, float]:
    """One epoch with one optimizer/scheduler step per mini-batch (Issue #871).

    Every batch carries its forced guided first code; the loss is the per-batch
    mean of reconstruction + quantisation.  ``audit`` records the two terms'
    gradient shares and the reconstruction gradient that reaches the guided
    codebook row (the paper's learnable supervised codebook).
    """
    raw = model.module if isinstance(model, DDP) else model
    model.train()
    core_parameters = _named_parameters(model, CORE_MODULE_PREFIXES) if audit is not None else []
    guided_codebook = raw.rq.vq_layers[0].get_code_embs()
    if audit is not None:
        audit.setdefault("batches", [])
    audit_left = int(audit_batches) if audit is not None else 0
    totals = {"loss": 0.0, "reconstruction": 0.0, "quantization": 0.0}
    first_code_grads: list[float] = []
    steps = 0
    for batch, first_codes in loader:
        batch = batch.to(device, non_blocking=True)
        first_codes = first_codes.to(device)
        optimizer.zero_grad(set_to_none=True)
        reconstructed, quant_parts, _, tokens = model(batch, first_codes=first_codes)
        loss, components = criterion(reconstructed, batch, quant_parts)
        reconstruction = components["reconstruction"]
        quantization = components["quantization"]
        if not torch.isfinite(loss):
            raise RuntimeError("RQ-VAE loss became non-finite")
        grad = torch.autograd.grad(reconstruction, guided_codebook,
                                   retain_graph=True, allow_unused=True)[0]
        first_code_grads.append(float(grad.detach().norm()) if grad is not None else 0.0)
        if audit_left > 0:
            terms = {"reconstruction": reconstruction, "quantization": quantization}
            term_norms = {name: _gradient_norm(terms[name], core_parameters)
                          for name in AUDIT_TERMS}
            total_norm = _gradient_norm(loss, core_parameters)
            audit["batches"].append({
                "step": steps,
                "losses": {name: float(terms[name].detach()) for name in AUDIT_TERMS},
                "grad_norm": term_norms,
                "grad_norm_total": total_norm,
                "grad_norm_share": {
                    name: (term_norms[name] / total_norm if total_norm > 0 else 0.0)
                    for name in AUDIT_TERMS
                },
                "guided_index_matches": bool(torch.equal(tokens[:, 0], first_codes)),
                "first_code_recon_grad": first_code_grads[-1],
            })
            audit_left -= 1
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()
        totals["loss"] += float(loss.detach())
        totals["reconstruction"] += float(reconstruction.detach())
        totals["quantization"] += float(quantization.detach())
        steps += 1
    steps = max(steps, 1)
    return {
        "loss": totals["loss"] / steps,
        "reconstruction": totals["reconstruction"] / steps,
        "quantization": totals["quantization"] / steps,
        "steps": float(steps),
        "first_code_recon_grad": float(np.mean(first_code_grads)) if first_code_grads else 0.0,
    }


def accumulate_rqvae_chunks(model, loader, criterion, device, total_items, epoch):
    """Backprop one update over all chunks with per-item equal weighting.

    Each chunk's criterion is already a per-item mean.  A chunk with ``b`` items
    therefore contributes ``b / N_total`` so every item has weight
    ``1 / N_total`` in the accumulated update.  This equals the old
    ``1 / n_chunks`` when every chunk has the same size, and only changes the
    tail chunk's per-item contribution when it is shorter.

    The first-layer reconstruction diagnostic uses the same coefficient and is
    reported as the norm of the summed direct gradient, which can be compared
    with a single-batch reference.  The per-chunk means are returned together
    with their weights so logging can use the same item-count reduction.
    """
    raw_module = model.module if isinstance(model, DDP) else model
    code_param = raw_module.rq.vq_layers[0].get_code_embs()
    losses: list[float] = []
    recons: list[float] = []
    quants: list[float] = []
    weights: list[float] = []
    first_code_grad = None
    denominator = float(max(1, total_items))
    for batch, first_codes in loader:
        batch = batch.to(device, non_blocking=True)
        first_codes = first_codes.to(device)
        reconstructed, quant_parts, _, _ = model(batch, first_codes=first_codes)
        # 唯一接入点：损失项与权重在 losses/ 里，这里只拿到总损失与分项。
        loss, components = criterion(reconstructed, batch, quant_parts)
        recon_loss = components["reconstruction"]
        if not torch.isfinite(loss):
            raise RuntimeError(f"RQ-VAE loss became non-finite at epoch {epoch}")
        weight = float(batch.size(0)) / denominator
        # Issue 481: the reconstruction gradient that reaches the forced
        # first-layer code vector, captured before the full backward so the
        # commitment/codebook terms cannot be confused with it.  Issue #699
        # applies the same item-count coefficient here.
        _g = torch.autograd.grad(recon_loss * weight, code_param,
                                 retain_graph=True, allow_unused=True)[0]
        if _g is not None:
            first_code_grad = (_g.detach().clone() if first_code_grad is None
                               else first_code_grad + _g.detach())
        quants.append(float(components["quantization"].detach()))
        (loss * weight).backward()
        losses.append(float(loss.detach()))
        recons.append(float(recon_loss.detach()))
        weights.append(weight)
    first_code_total = (float(first_code_grad.norm())
                        if first_code_grad is not None else 0.0)
    return losses, recons, quants, weights, first_code_total


def _weighted_mean(values: list[float], weights: list[float]) -> float:
    denominator = sum(weights)
    if not values or denominator == 0:
        return 0.0
    return sum(value * weight for value, weight in zip(values, weights)) / denominator


def main(scale_audit: dict | None = None) -> None:
    # === DDP 初始化 ===
    if _single_card_mode():
        # One process, one rank, no process group: every collective below is
        # guarded by world_size > 1 and therefore skipped.
        rank, world_size, local_rank = 0, 1, 0
        global BATCH_SIZE_PER_RANK
        BATCH_SIZE_PER_RANK = SINGLE_CARD_BATCH
        if torch.cuda.is_available():
            torch.cuda.set_device(0)
            device = torch.device("cuda:0")
        else:
            device = torch.device("cpu")
        print("[single card] one process, one rank, per-process batch %d"
              % BATCH_SIZE_PER_RANK, flush=True)
    elif "RANK" in os.environ and int(os.environ.get("RANK", -1)) >= 0:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        if world_size == 1:
            # A one-rank group is the single-card case reached through torchrun:
            # keep the four-rank global batch so the optimisation does not move.
            BATCH_SIZE_PER_RANK = SINGLE_CARD_BATCH
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank, world_size, local_rank = 0, 1, 0
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    set_seed(SEED + rank)
    embeddings = maybe_apply_pca(load_embeddings(EMBEDDING_FILE), PCA_DIM, SEED)
    train_frame = pd.read_parquet(TRAIN_FILE)
    train_ids = np.unique(train_frame["target"].to_numpy(dtype=np.int64))
    if train_ids.size == 0 or train_ids.min() < 0 or train_ids.max() >= len(embeddings):
        raise ValueError("Training target item ids do not match the embedding rows")

    all_embeddings = torch.from_numpy(embeddings)
    train_embeddings = all_embeddings[torch.from_numpy(train_ids)]
    config = _tokenizer_config()
    model = RQVAE(config, in_dim=embeddings.shape[1], distance=DISTANCE).to(device)
    if XAVIER_INIT:
        initialize_tiger_weights(model)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    buckets_path = REPO_ROOT / "results" / "research" / "issue354" / "guided_sid_buckets.npz"
    bucket_all = torch.from_numpy(np.load(buckets_path)["buckets"].astype(np.int64))
    bucket_train = bucket_all[torch.from_numpy(train_ids)]
    train_dataset = TensorDataset(train_embeddings, bucket_train)
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=SEED, drop_last=False) if world_size > 1 else None
    loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE_PER_RANK,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
        persistent_workers=False,  # 2026-09-24: 关闭避免每个 epoch 都 fork 一次
    )

    if OPTIMIZER.lower() == "adagrad":
        optimizer = torch.optim.Adagrad(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps = max(1, EPOCHS * len(loader))
    warmup_steps = max(0, WARMUP_EPOCHS * len(loader))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if total_steps <= warmup_steps:
            return 1.0
        return max(0.0, float(total_steps - step) / float(total_steps - warmup_steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if rank == 0:
        print(f"[RecBole RQ-VAE] device={device} all_items={len(all_embeddings)} train_items={len(train_embeddings)} world_size={world_size}", flush=True)
        print(f"[RecBole RQ-VAE] config: epochs={EPOCHS} batch_size_per_rank={BATCH_SIZE_PER_RANK} total_batch={BATCH_SIZE_PER_RANK*world_size} lr={LR}", flush=True)
        _record(rank, "train_start", config_sha256=CONFIG.sha256, config_path=CONFIG.path, epochs=EPOCHS, batch_size_per_rank=BATCH_SIZE_PER_RANK, total_batch_size=BATCH_SIZE_PER_RANK*world_size, lr=LR, weight_decay=WEIGHT_DECAY, hidden_sizes=list(HIDDEN_SIZES), codebook_num=CODEBOOK_NUM, codebook_size=list(CODEBOOK_SIZE), codebook_dim=CODEBOOK_DIM, beta=BETA, vq_type=VQ_TYPE, ema_decay=EMA_DECAY, sk_epsilon=SK_EPSILON, sk_iters=SK_ITERS, pca_dim=PCA_DIM, xavier_init=XAVIER_INIT, warmup_epochs=WARMUP_EPOCHS, gradient_clip_norm=GRADIENT_CLIP_NORM, optimizer=OPTIMIZER, seed=SEED, num_workers=NUM_WORKERS, eval_interval=EVAL_INTERVAL, early_stop="disabled", all_items=len(all_embeddings), train_items=len(train_embeddings), embedding_shape=list(embeddings.shape), world_size=world_size)

        _record(rank, "train_start_details", steps_per_epoch=len(loader),
                per_batch_optimizer_step=True, optimizer_steps_per_epoch=len(loader),
                total_steps=total_steps, warmup_steps=warmup_steps,
                scheduler="warmup_linear_per_batch", scheduler_step="per_batch",
                guided_level=0, guided_codebook_learnable=True,
                paper_levels=6, local_levels=CODEBOOK_NUM,
                paper_codebook_size=256, bucket_budget=255,
                bucket_source="results/research/issue354/guided_sid_buckets.npz")

    # === codebook init: only rank 0 (codebook 不是 DDP 参数, 全 rank 共享) ===
    if rank == 0:
        print("[RecBole RQ-VAE] initializing codebooks with KMeans", flush=True)
    raw_module = model.module if isinstance(model, DDP) else model
    with torch.no_grad():
        raw_module.init_codebook(train_embeddings.to(device), bucket_train.to(device))
    if world_size > 1:
        dist.barrier()

    # Stage3 only consumes the final-epoch weights, so tracking the best
    # collision across epochs would be misleading; keep the last evaluation.
    final_collision = float("inf")
    final_raw_unique = 0
    codebook_sizes = list(config.codebook_size)

    for epoch in range(1, EPOCHS + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch - 1)
        _epoch_t0 = time.time()
        # Issue #871: one optimizer/scheduler step per mini-batch; the schedule
        # horizon already counts every batch.
        stats = train_epoch(model, loader, CRITERION, device, optimizer, scheduler,
                            GRADIENT_CLIP_NORM,
                            audit=scale_audit if epoch == 1 else None)
        epoch_time_s = round(time.time() - _epoch_t0, 3)

        local = torch.tensor([stats["loss"], stats["reconstruction"]], device=device)
        if world_size > 1:
            dist.all_reduce(local, op=dist.ReduceOp.SUM)
        avg_loss, avg_recon = (float(value) / max(world_size, 1)
                              for value in local.tolist())
        avg_quant = stats["quantization"]
        first_code_recon_grad = stats["first_code_recon_grad"]
        cur_lr = optimizer.param_groups[0]["lr"]

        # Issue 481: per-epoch codebook occupancy and SID collision.
        if rank == 0:
            for layer in raw_module.rq.vq_layers:
                layer._skip_ddp_reduce = True
            try:
                with torch.no_grad():
                    epoch_tokens = raw_module.get_indices(
                        all_embeddings.to(device), infer_use_sk=False,
                        first_codes=bucket_all.to(device),
                    ).cpu().numpy().astype(np.int64)
            finally:
                for layer in raw_module.rq.vq_layers:
                    layer._skip_ddp_reduce = False
            epoch_unique = int(len(np.unique(epoch_tokens, axis=0)))
            epoch_collision = 1.0 - epoch_unique / len(epoch_tokens)
            final_collision = epoch_collision
            final_raw_unique = epoch_unique
            print(
                f"[RQ-VAE] epoch={epoch} loss={avg_loss:.8f} recon={avg_recon:.8f} "
                f"quant={avg_quant:.6f} lr={cur_lr:.3e} raw_unique={epoch_unique}/{len(epoch_tokens)} "
                f"collision={epoch_collision:.6f} first_grad={first_code_recon_grad:.6f} "
                f"steps={int(stats['steps'])} time={epoch_time_s}s",
                flush=True,
            )
            _record(rank, "train", epoch=epoch, loss=avg_loss, recon=avg_recon,
                    lr=cur_lr, epoch_time_s=epoch_time_s,
                    cumulative_time_s=round(time.time() - _T0, 3),
                    quant=avg_quant,
                    first_code_recon_grad=first_code_recon_grad,
                    optimizer_steps=stats["steps"],
                    raw_unique=epoch_unique, raw_total=len(epoch_tokens),
                    collision=epoch_collision,
                    level_unique=[int(len(np.unique(epoch_tokens[:, j])))
                                  for j in range(epoch_tokens.shape[1])])
        if world_size > 1:
            dist.barrier()

    # === 训练结束: only rank 0 保存终点 checkpoint 并导出 SID ===
    # Stage3 只接受训练终点权重；不保留任何中间或"最优 collision"快照。
    if rank == 0:
        final_state = {
            name: value.detach().cpu().clone()
            for name, value in raw_module.state_dict().items()
        }
        CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": final_state,
                "epoch": EPOCHS,
                "collision": final_collision,
                "selection": "final_epoch",
            },
            CHECKPOINT,
        )
        _record(
            rank, "ckpt_saved", epoch=EPOCHS, path=str(CHECKPOINT),
            reason="final_epoch", collision=final_collision,
            raw_unique=final_raw_unique,
        )
        raw_module.eval()
        # Skip DDP all_reduce inside VQLayer.forward during the export
        # inference pass — rank 1-3 are stuck in barrier, would deadlock.
        for layer in raw_module.rq.vq_layers:
            layer._skip_ddp_reduce = True
        try:
            with torch.no_grad():
                raw_tokens = raw_module.get_indices(
                    all_embeddings.to(device), infer_use_sk=False,
                    first_codes=bucket_all.to(device),
                ).cpu().numpy().astype(np.int64)
        finally:
            for layer in raw_module.rq.vq_layers:
                layer._skip_ddp_reduce = False
        sid = _extend_collisions(raw_tokens, codebook_sizes)
        if len(np.unique(sid, axis=0)) != len(sid):
            raise RuntimeError("RecBole SID extension failed to make item codes unique")
        OUTPUT_SID.parent.mkdir(parents=True, exist_ok=True)
        np.save(OUTPUT_SID, sid)
        payload = {str(item_id): [int(value) for value in row] for item_id, row in enumerate(sid)}
        OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        # Issue 481: reload the saved checkpoint into a fresh model and require
        # the same SID; a mismatch means the state was not self-contained.
        reloaded = RQVAE(config, in_dim=embeddings.shape[1], distance=DISTANCE).to(device)
        reloaded.load_state_dict(torch.load(CHECKPOINT, map_location=device)["state_dict"])
        reloaded.eval()
        for layer in reloaded.rq.vq_layers:
            layer._skip_ddp_reduce = True
        try:
            with torch.no_grad():
                reloaded_tokens = reloaded.get_indices(
                    all_embeddings.to(device), infer_use_sk=False,
                    first_codes=bucket_all.to(device),
                ).cpu().numpy().astype(np.int64)
        finally:
            for layer in reloaded.rq.vq_layers:
                layer._skip_ddp_reduce = False
        reload_match = bool(np.array_equal(reloaded_tokens, raw_tokens))
        sid_sha256 = hashlib.sha256(sid.tobytes()).hexdigest()
        _record(rank, "reload_check", epoch=EPOCHS, match=reload_match,
                sid_sha256=sid_sha256, path=str(CHECKPOINT))
        print(f"[RQ-VAE] reload_check match={reload_match} sid_sha256={sid_sha256}", flush=True)
        if not reload_match:
            raise RuntimeError("checkpoint reload produced a different SID")
        print(f"[RecBole RQ-VAE] exported raw_shape={raw_tokens.shape} sid_shape={sid.shape} unique={len(np.unique(sid, axis=0))} -> {OUTPUT_SID}", flush=True)
        _record(rank, "train_end", total_wall_time_s=round(time.time() - _T0, 3), final_collision=final_collision, checkpoint_selection="final_epoch", sid_shape=list(sid.shape), output_sid=str(OUTPUT_SID), output_json=str(OUTPUT_JSON), unique_after_extend=len(np.unique(sid, axis=0)))

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


#: The single-card contract of the frozen recipe. On a host with one visible
#: card the trainer runs in this process as the only rank instead of forking
#: four, and the per-process batch is the four-rank global batch, so the
#: optimisation regime does not move: the same six optimizer steps per epoch
#: over the same samples, only the order of the summation differs.
SINGLE_GPU_ENV = "GENREC_SINGLE_GPU"
SINGLE_CARD_BATCH = 4096


def _visible_card_count() -> int:
    """How many cards this process can actually see."""
    try:
        return max(1, int(torch.cuda.device_count()))
    except Exception:  # noqa: BLE001 - a host without torch still has to run CPU
        return 0


def _single_card_mode() -> bool:
    return os.environ.get(SINGLE_GPU_ENV) == "1"


def _launch_via_torchrun() -> None:
    """Four ranks on a four-card host; this process alone when there is one card.

    The frozen recipe starts four ranks through the framework's launcher. On a
    host with a single visible card that launch cannot work: ranks 1 to 3 ask
    for ``cuda:1`` to ``cuda:3`` and torch aborts with 'invalid device ordinal'.
    A one-card host therefore runs in this process, with the four-rank global
    batch and no process group.
    """
    if int(os.environ.get("RANK", -1)) >= 0:
        return  # 已经在 torchrun 启动的子进程里
    if _visible_card_count() <= 1:
        os.environ[SINGLE_GPU_ENV] = "1"
        return
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = _LAUNCHER["visible_dev"]
    env["NCCL_IB_DISABLE"]     = "1"
    env["NCCL_P2P_DISABLE"]    = "1"
    env["NCCL_SHM_DISABLE"]    = "1"
    env["NCCL_TIMEOUT"]        = "3600"
    env["TORCH_NCCL_BLOCKING_WAIT"] = "1"
    # The four ranks are started by the framework's launcher, not by this file:
    # the port, the world size, the working directory and the log belong to the
    # frozen contract, so that no candidate has to re-implement them.
    sys.path.insert(0, str(REPO_ROOT))
    from tools.research.stage2 import contract as stage2_contract
    from tools.research.stage2 import launcher as stage2_launcher
    rc = stage2_launcher.launch(
        entry=_LAUNCHER["script"], result_dir=RESULT_DIR,
        port=stage2_contract.STAGE2_PORT, world_size=int(_LAUNCHER["nproc"]),
        python=_LAUNCHER["torchrun"].rsplit("/", 1)[0] + "/python3.9",
        env_extra={k: env[k] for k in ("CUDA_VISIBLE_DEVICES", "NCCL_IB_DISABLE",
                                       "NCCL_P2P_DISABLE", "NCCL_SHM_DISABLE",
                                       "NCCL_TIMEOUT", "TORCH_NCCL_BLOCKING_WAIT")})
    sys.exit(rc)


if __name__ == "__main__":
    _launch_via_torchrun()
    main()
