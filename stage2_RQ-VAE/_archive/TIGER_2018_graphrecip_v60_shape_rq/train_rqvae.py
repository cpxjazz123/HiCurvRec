"""TIGER + Issue #1148 v60 frozen-L1 residual shape mode (Stage-2 only).

L1 tokens come from the frozen Phase-1 encoder/codebook on every step.  The
trainable model encodes the residual ``r = z - q1`` and owns only L2/L3.  The
shape readout reads ``r``, so the L1 path receives no gradient.  ``model/`` is
byte-identical to the frozen baseline (4/4 files).

What is ported from iter48, and only this:
  * the full `history[-1] -> target` transition stream with duplicates kept,
    drawn by an INDEPENDENT sampler so the item batch is untouched;
  * a three-level residual contrastive loss, `cdist(p=2)` logits scaled by
    1/temperature, cross-entropy against the true successor, duplicate-target
    candidates masked out and source==target rows dropped;
  * the delayed ramp 0 -> behaviour_weight_max.

The ramp is expressed in epochs instead of the original 40,000 global steps:
iter48 raised the weight over the last 50% of its budget, so here it ramps over
the last 50% of the 3000-epoch budget, i.e. from epoch 1500 to epoch 3000.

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
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path
from itertools import cycle
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset, DistributedSampler
from tqdm import tqdm

from model import RQVAE
import shape_mode as SM
import v60_wiring as W
import v60_export as VX

PHASE1_CKPT = W.PHASE1_CKPT
PHASE1_SHA256 = W.PHASE1_SHA256


# === Paths (CLAUDE.md 19b0): derived from the repo marker, never absolute ===
ARM_NAME = "TIGER_2018_graphrecip_v60_shape_rq"
ARM_VARIANT = "R60SHAPE"


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if all((candidate / marker).is_dir() for marker in ("stage2_RQ-VAE", "results", "stage1_GeneEmbedding")):
            return candidate
    raise FileNotFoundError("no repository root above this tree holds stage2_RQ-VAE, results and stage1_GeneEmbedding")


REPO_ROOT = _repo_root()
FROZEN_DELTA = REPO_ROOT / "results/research/issue1151/frozen_delta.npz"
FROZEN_DELTA_SHA256 = "f1ea4cc23722bf84527018d2bca8c541b02baa979e03d41b1ccead86f3bcb57d"
COLLAPSE_RATIO = 0.7
RESULT_DIR = REPO_ROOT / "results" / "stage2_RQ-VAE" / ARM_NAME
EMBEDDING_FILE = REPO_ROOT / "stage1_GeneEmbedding" / "output_2018" / "sentence_t5.npy"
TRAIN_FILE = REPO_ROOT / "results" / "stage0_build_parquet_2018" / "train.parquet"
OUTPUT_SID = RESULT_DIR / "sids_for_hgrec.npy"
OUTPUT_JSON = RESULT_DIR / "item_sids.json"
CHECKPOINT = RESULT_DIR / "rqvae_best.pth"
LOG_DIR = REPO_ROOT / "stage2_RQ-VAE" / ARM_NAME / "logs"
METRICS_PATH = LOG_DIR / "training_metrics.jsonl"


# === 硬编码超参 (原 argparse default 值, 保留原 TIGER 默认) ===
EPOCHS              = 1000   # owner instruction 2026-11-29: 2018 dataset runs the shortened budget
BATCH_SIZE_PER_RANK = 1024       # issue #1154: single-card micro-batch
GLOBAL_BATCH_SIZE   = 4096       # 1024 x 4 gradient accumulation on one card
LR                  = 1e-3
WEIGHT_DECAY        = 1e-4
HIDDEN_SIZES        = (512, 256, 128)
CODEBOOK_NUM        = 3
CODEBOOK_SIZE       = (256, 256, 256)
CODEBOOK_DIM        = 32
BETA                = 0.25
VQ_TYPE             = "vq"
EMA_DECAY           = 0.99
SK_EPSILON          = 0.003
SK_ITERS            = 50
PCA_DIM             = 0
XAVIER_INIT         = True
WARMUP_EPOCHS       = 50
GRADIENT_CLIP_NORM  = 1.0
OPTIMIZER           = "AdamW"
SEED                = 42
NUM_WORKERS         = 0  # 2026-09-24: 0 防 DDP fork storm (4 rank × 4 worker = 16 子进程在 barrier 后挂死)
EVAL_INTERVAL       = 50
def accumulation_steps(world_size: int) -> int:
    """Micro-batches per optimizer step; single card = 4 x 1024."""
    world = max(1, int(world_size))
    if GLOBAL_BATCH_SIZE % (BATCH_SIZE_PER_RANK * world):
        raise ValueError("global batch is not divisible by local batch")
    return max(1, GLOBAL_BATCH_SIZE // (BATCH_SIZE_PER_RANK * world))


def optimizer_step_due(batch_index: int, num_batches: int, accumulation: int) -> bool:
    """True on the last micro-batch of every accumulation window."""
    step = int(batch_index) + 1
    return step % int(accumulation) == 0 or step == int(num_batches)


# === 唯一新增机制: 历史 Iter48 (348aed182) 行为对比监督 ===
# 权重上限与温度沿用历史值; ramp 从 epoch RAMP_START_EPOCH 起线性升到
# BEHAVIOR_WEIGHT_MAX, 对应历史 20k/40k global step 的后半程。
# Issue #1148: same frozen delayed ramp/weight as the v58 graph readout.
SHAPE_WEIGHT_MAX        = 0.02
SHAPE_HUBER_DELTA       = 1.0
RAMP_START_EPOCH        = 500
COLLAPSE_MIN_RATIO      = 0.7
DIRECTION_COS_MAX       = 0.9
FROZEN_DELTA_FILE       = RESULT_DIR / "v60d_frozen_delta.pt"
# CLAUDE.md §2: Stage2 不设任何 early-stop — 固定跑满 EPOCHS,
# 候选是否采用完全交由下游 stage3 test_R@10 裁决.
# 保留 best-collision checkpoint 仅作为导出用的最后一次快照.


# === DDP launcher 配置 (与 stage3 不同 master_port 避免冲突) ===
# Issue #290: the framework's single-card launch contract.  The historical r48k2 ran four
# ranks with a 4x4096 global item batch; this host shows one card, so the same *global* batches
# run in one process (recorded deviation in results/research/issue290/INFRA.md).
SINGLE_GPU_ENV = "GENREC_SINGLE_GPU"

_LAUNCHER = {
    # the runner sits next to the interpreter that runs this file, so no absolute literal is needed
    "torchrun":    str(Path(sys.executable).parent / "torchrun"),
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


def shape_weight(epoch: int) -> float:
    """Delayed ramp for the frozen shape readout, same schedule as v58."""
    span = max(EPOCHS - RAMP_START_EPOCH, 1)
    alpha = min(max((epoch - RAMP_START_EPOCH) / span, 0.0), 1.0)
    return SHAPE_WEIGHT_MAX * alpha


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


def main() -> None:
    # === DDP 初始化 ===
    if os.environ.get(SINGLE_GPU_ENV) == "1":
        rank, world_size, local_rank = 0, 1, 0
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print("[single card] one process, one rank, the historical global batches", flush=True)
    elif "RANK" in os.environ and int(os.environ.get("RANK", -1)) >= 0:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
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
    phase1 = W.load_phase1(config, embeddings.shape[1], device)
    model = W.load_trainable(config, embeddings.shape[1], device)
    head = W.build_head(CODEBOOK_DIM).to(device)
    shape = SM.shape_target(REPO_ROOT / "assets" / "behavior_graph_2018" / "forward.npz")
    shape_arm = SM.half_split_components(shape)["item_arm"]
    if not FROZEN_DELTA.is_file() or W.sha256(FROZEN_DELTA) != FROZEN_DELTA_SHA256:
        raise RuntimeError("external frozen Delta is missing or has the wrong SHA")
    frozen = np.load(FROZEN_DELTA, allow_pickle=False)
    frozen_delta = torch.from_numpy(frozen["delta"]).to(device).float()
    frozen_delta_perm = torch.from_numpy(frozen["delta_perm"]).to(device).float()
    frozen_delta.requires_grad_(False); frozen_delta_perm.requires_grad_(False)
    shape_valid = torch.from_numpy(shape["valid"]).to(device)
    # External fixed target: the same frozen Delta is reused for every epoch.
    frozen_r0 = W.frozen_residual(phase1, all_embeddings.to(device))
    arm_full = torch.from_numpy(shape_arm).to(device).bool()
    frozen_selected = torch.where(arm_full[:, None], frozen_delta_perm, frozen_delta).detach()
    frozen_delta_sha = FROZEN_DELTA_SHA256
    frozen_r0 = W.frozen_residual(phase1, all_embeddings.to(device))
    direction_cos = W.direction_cosine(head, frozen_r0, frozen_selected, shape_valid)
    if not W.direction_gate(direction_cos, max_abs=DIRECTION_COS_MAX):
        raise RuntimeError(f"v60e direction gate failed: |cos|={abs(direction_cos):.6f} >= {DIRECTION_COS_MAX}")
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
        for parameter in head.parameters():
            dist.broadcast(parameter.data, 0)

    train_dataset = TensorDataset(train_embeddings, torch.from_numpy(train_ids.astype(np.int64)))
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
        optimizer = torch.optim.Adagrad(list(model.parameters()) + list(head.parameters()), lr=LR, weight_decay=WEIGHT_DECAY)
    else:
        optimizer = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=LR, weight_decay=WEIGHT_DECAY)
    # Issue #290: the single-card transcription of the four-rank protocol — one optimizer step per
    # epoch over the accumulated per-rank batches (the gradient of the four-rank mean), and one pair
    # batch per epoch (the historical per-rank contrastive pool).
    total_steps = max(1, EPOCHS)
    warmup_steps = max(0, WARMUP_EPOCHS)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if total_steps <= warmup_steps:
            return 1.0
        return max(0.0, float(total_steps - step) / float(total_steps - warmup_steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if rank == 0:
        print(f"[RecBole RQ-VAE] device={device} all_items={len(all_embeddings)} train_items={len(train_embeddings)} world_size={world_size}", flush=True)
        print(f"[RecBole RQ-VAE] config: epochs={EPOCHS} batch_size_per_rank={BATCH_SIZE_PER_RANK} total_batch={BATCH_SIZE_PER_RANK*world_size*accumulation_steps(world_size)} lr={LR}", flush=True)
        _record(rank, "train_start", epochs=EPOCHS, batch_size_per_rank=BATCH_SIZE_PER_RANK, total_batch_size=BATCH_SIZE_PER_RANK*world_size*accumulation_steps(world_size), lr=LR, weight_decay=WEIGHT_DECAY, hidden_sizes=list(HIDDEN_SIZES), codebook_num=CODEBOOK_NUM, codebook_size=list(CODEBOOK_SIZE), codebook_dim=CODEBOOK_DIM, beta=BETA, vq_type=VQ_TYPE, ema_decay=EMA_DECAY, sk_epsilon=SK_EPSILON, sk_iters=SK_ITERS, pca_dim=PCA_DIM, xavier_init=XAVIER_INIT, warmup_epochs=WARMUP_EPOCHS, gradient_clip_norm=GRADIENT_CLIP_NORM, optimizer=OPTIMIZER, seed=SEED, num_workers=NUM_WORKERS, eval_interval=EVAL_INTERVAL, early_stop="disabled", all_items=len(all_embeddings), train_items=len(train_embeddings), embedding_shape=list(embeddings.shape), world_size=world_size, frozen_delta_sha=frozen_delta_sha, frozen_delta_file=str(FROZEN_DELTA_FILE), direction_cos=direction_cos, direction_cos_max=DIRECTION_COS_MAX, collapse_min_ratio=COLLAPSE_MIN_RATIO, mechanism="v60_frozen_l1_residual_shape", phase1_checkpoint=str(PHASE1_CKPT), phase1_sha256=PHASE1_SHA256, shape_weight_max=SHAPE_WEIGHT_MAX, shape_ramp_start_epoch=RAMP_START_EPOCH, source="348aed182")

    raw_module = model.module if isinstance(model, DDP) else model

    # Stage3 only consumes the final-epoch weights, so tracking the best
    # collision across epochs would be misleading; keep the last evaluation.
    final_collision = float("inf")
    final_raw_unique = 0
    codebook_sizes = list(config.codebook_size)

    for epoch in range(1, EPOCHS + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch - 1)
        model.train()
        phase1.eval()
        head.train()
        losses: list[float] = []
        recons: list[float] = []
        shape_losses: list[float] = []
        epoch_weight = shape_weight(epoch)
        _epoch_t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        accum = accumulation_steps(world_size)
        for step_index, (batch, ids) in enumerate(loader):
            batch = batch.to(device, non_blocking=True)
            ids = ids.to(device, non_blocking=True)
            out = W.forward_v60(raw_module, phase1, batch)
            loss, recon_loss = raw_module.compute_loss(batch, out["reconstructed"], out["quant_loss"])
            target_delta = frozen_selected[ids].to(dtype=out["residual"].dtype)
            aux = SM.graph_coordinate_loss(
                head, out["residual"], target_delta, shape_valid[ids],
                weight=epoch_weight, delta=SHAPE_HUBER_DELTA,
            )
            total = loss + aux
            if not torch.isfinite(total):
                raise RuntimeError(f"RQ-VAE loss became non-finite at epoch {epoch}")
            (total / accum).backward()
            losses.append(float(loss.detach()))
            recons.append(float(recon_loss.detach()))
            shape_losses.append(float(aux.detach()))
            if optimizer_step_due(step_index, len(loader), accum):
                if world_size > 1:
                    for parameter in head.parameters():
                        if parameter.grad is not None:
                            dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
                            parameter.grad /= world_size
                if GRADIENT_CLIP_NORM > 0:
                    torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), GRADIENT_CLIP_NORM)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        epoch_time_s = round(time.time() - _epoch_t0, 3)

        local_loss = torch.tensor(float(np.mean(losses)) if losses else 0.0, device=device)
        local_recon = torch.tensor(float(np.mean(recons)) if recons else 0.0, device=device)
        local_shape = torch.tensor(float(np.mean(shape_losses)) if shape_losses else 0.0, device=device)
        if world_size > 1:
            dist.all_reduce(local_loss, op=dist.ReduceOp.SUM)
            dist.all_reduce(local_recon, op=dist.ReduceOp.SUM)
            dist.all_reduce(local_shape, op=dist.ReduceOp.SUM)
        avg_loss = float(local_loss.item()) / max(world_size, 1)
        avg_recon = float(local_recon.item()) / max(world_size, 1)
        avg_shape = float(local_shape.item()) / max(world_size, 1)
        cur_lr = optimizer.param_groups[0]["lr"]
        live_all = W.residual_stream(raw_module, phase1, all_embeddings.to(device))
        collapse = W.collapse_gate(live_all, frozen_r0, min_ratio=COLLAPSE_MIN_RATIO)
        collapse_ratio = collapse["ratio"]
        if not collapse["pass"]:
            raise RuntimeError(f"COLLAPSE: mean||r|| ratio {collapse_ratio:.6f} < {COLLAPSE_MIN_RATIO}")

        if epoch % EVAL_INTERVAL != 0 and epoch != EPOCHS:
            if rank == 0:
                print(f"[RQ-VAE] epoch={epoch} loss={avg_loss:.8f} recon={avg_recon:.8f} shape={avg_shape:.6f} w={epoch_weight:.3f} lr={cur_lr:.3e} time={epoch_time_s}s", flush=True)
                _record(rank, "train", epoch=epoch, loss=avg_loss, recon=avg_recon, shape_loss=avg_shape, shape_weight=epoch_weight, collapse_ratio=collapse_ratio, lr=cur_lr, epoch_time_s=epoch_time_s, cumulative_time_s=round(time.time() - _T0, 3))
            continue

        model.eval()
        for layer in raw_module.rq.vq_layers:
            layer._skip_ddp_reduce = True
        raw_unique = None
        collision_v = None
        try:
            if rank == 0:
                with torch.no_grad():
                    raw_tokens = W.encode_tokens(raw_module, phase1, all_embeddings.to(device)).cpu().numpy().astype(np.int64)
                raw_unique = int(len(np.unique(raw_tokens, axis=0)))
                collision_v = 1.0 - raw_unique / len(raw_tokens)
                final_collision = collision_v
                final_raw_unique = raw_unique
                print(
                    f"[RQ-VAE] epoch={epoch} loss={avg_loss:.8f} recon={avg_recon:.8f} "
                    f"lr={cur_lr:.3e} raw_unique={raw_unique}/{len(raw_tokens)} "
                    f"collision={collision_v:.6f} time={epoch_time_s}s",
                    flush=True,
                )
                _record(
                    rank, "train", epoch=epoch, loss=avg_loss, recon=avg_recon,
                    shape_loss=avg_shape, shape_weight=epoch_weight, collapse_ratio=collapse_ratio, lr=cur_lr,
                    epoch_time_s=epoch_time_s,
                    cumulative_time_s=round(time.time() - _T0, 3),
                    raw_unique=raw_unique, raw_total=len(raw_tokens), collision=collision_v,
                )
        finally:
            for layer in raw_module.rq.vq_layers:
                layer._skip_ddp_reduce = False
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
                raw_tokens = W.encode_tokens(raw_module, phase1, all_embeddings.to(device)).cpu().numpy().astype(np.int64)
        finally:
            for layer in raw_module.rq.vq_layers:
                layer._skip_ddp_reduce = False
        sid = _extend_collisions(raw_tokens, codebook_sizes)
        if len(np.unique(sid, axis=0)) != len(sid):
            raise RuntimeError("RecBole SID extension failed to make item codes unique")
        VX.assert_frozen_l1(sid)
        OUTPUT_SID.parent.mkdir(parents=True, exist_ok=True)
        np.save(OUTPUT_SID, sid)
        payload = {str(item_id): [int(value) for value in row] for item_id, row in enumerate(sid)}
        OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        source_files = (Path(__file__), Path(__file__).with_name('v60_export.py'),
                        Path(__file__).with_name('v60_wiring.py'),
                        Path(__file__).with_name('shape_mode.py'))
        VX.write_manifest(RESULT_DIR, OUTPUT_JSON, source_files=source_files)
        print(f"[RecBole RQ-VAE] exported raw_shape={raw_tokens.shape} sid_shape={sid.shape} unique={len(np.unique(sid, axis=0))} -> {OUTPUT_SID}", flush=True)
        _record(rank, "train_end", total_wall_time_s=round(time.time() - _T0, 3), final_collision=final_collision, checkpoint_selection="final_epoch", sid_shape=list(sid.shape), output_sid=str(OUTPUT_SID), output_json=str(OUTPUT_JSON), unique_after_extend=len(np.unique(sid, axis=0)))

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


def _launch_via_torchrun() -> None:
    """2026-09-22: 与 stage3 同款, 但不同端口 (50202). 顶层调用时自动 fork 4 卡 DDP."""
    if int(os.environ.get("RANK", -1)) >= 0:
        return  # 已经在 torchrun 启动的子进程里
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = _LAUNCHER["visible_dev"]
    env["NCCL_IB_DISABLE"]     = "1"
    env["NCCL_P2P_DISABLE"]    = "1"
    env["NCCL_SHM_DISABLE"]    = "1"
    env["NCCL_TIMEOUT"]        = "3600"
    env["TORCH_NCCL_BLOCKING_WAIT"] = "1"
    cmd = [
        _LAUNCHER["torchrun"],
        "--standalone",
        f"--nproc_per_node={_LAUNCHER['nproc']}",
        f"--master_port={_LAUNCHER['master_port']}",
        _LAUNCHER["script"],
    ]
    with open(_LAUNCHER["log"], "w", encoding="utf-8") as fout:
        rc = subprocess.call(cmd, stdout=fout, stderr=subprocess.STDOUT, env=env)
    sys.exit(rc)


if __name__ == "__main__":
    _launch_via_torchrun()
    main()
