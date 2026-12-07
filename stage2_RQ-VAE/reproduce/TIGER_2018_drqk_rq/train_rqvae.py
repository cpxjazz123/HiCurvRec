"""DRQ-VAE (arXiv:2606.01844v1): continuous VAE, then post-hoc residual K-Means.

Stage 1 trains the encoder/decoder with the reconstruction objective
L = E||x - D(E(x))||^2 (paper Sec. 4; the base DRQ-VAE sets the optional
contrastive weight to zero).  The RQ stack and its STE are not in the graph.
Stage 2 fits the discrete SIDs post hoc: level 1 K-Means on the frozen encoder
output z, then residual K-Means for the next levels; the centroids replace the
codebooks and the exported SID is what the saved checkpoint reproduces.

O_pi and K_eff = 1/O_pi are the paper's diagnostics (Eq. 1); they are computed
on the fitted codebooks by ``drqk.overlap_rate`` / ``effective_codebook_size``.

2026-09-22 改造 (CLAUDE.md §1 + §3):
- 参数全部硬编码为模块常量 (禁 argparse/CLI flag)
- 加 _launch_via_torchrun 自动 fork 4 卡 DDP (nproc=4, master_port=50202, 避免与 stage3 的 50201 冲突)
- 加全程 metrics JSONL 收集器 (每个 train/eval/ckpt_saved/train_end 一行)

2026-10-01 改造 (CLAUDE.md §2):
- 删除 PATIENCE / stale 计数与 early-stop 分支, 固定跑满 EPOCHS
- checkpoint 只在训练结束时保存一次 (final_epoch)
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

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset, DistributedSampler
from tqdm import tqdm

from model import RQVAE
from drqk import continuous_reconstruction, residual_kmeans_refit


# === Paths (CLAUDE.md 19b0): derived from the repo marker, never absolute ===
ARM_NAME = "TIGER_2018_drqk_rq"
ARM_VARIANT = "R48C0A"


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if all((candidate / marker).is_dir() for marker in ("stage2_RQ-VAE", "results", "stage1_GeneEmbedding")):
            return candidate
    raise FileNotFoundError("no repository root above this tree holds stage2_RQ-VAE, results and stage1_GeneEmbedding")


REPO_ROOT = _repo_root()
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
BATCH_SIZE_PER_RANK = 4096       # Issue #290: the historical per-rank batch; the four-rank gradient is accumulated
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
# CLAUDE.md §2: Stage2 不设任何 early-stop — 固定跑满 EPOCHS,
# 候选是否采用完全交由下游 stage3 test_R@10 裁决.
# 保留 best-collision checkpoint 仅作为导出用的最后一次快照.

# === Issue #862: per-batch updates and the paper's Var(Z) diagnostics ===
# The scheduler horizon stays 1000 epochs even in short diagnostic runs, as the
# paper's optimisation budget is defined there; each epoch now has one update
# per mini-batch.  Stage 1 is the continuous reconstruction only, so the RQ
# parameters must receive neither gradient nor update.
SCHEDULE_EPOCHS = 1000
AUDIT_TERMS = ("reconstruction",)
CORE_MODULE_PREFIXES = ("encoder.", "decoder.")
RQ_MODULE_PREFIXES = ("rq.",)
SCALE_AUDIT_BATCHES = 5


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


def continuous_reconstruction_loss(reconstructed, target):
    """Paper Eq. (2): per-item squared L2, averaged over the batch."""
    squared = (reconstructed - target).pow(2)
    if squared.dim() > 1:
        squared = squared.flatten(1).sum(dim=-1)
    return squared.mean()


def continuous_chunk_loss(loss, chunk_items, total_items):
    """Weight a per-chunk item mean by its exact share of the epoch items."""
    return loss * (float(chunk_items) / float(total_items))


def save_final_checkpoint_and_export(model, embeddings, checkpoint, output_sid,
                                     output_json, codebook_sizes, final_collision,
                                     epoch, seed):
    """Fit the residual codebooks, then save the endpoint and export its SID.

    The checkpoint and the exported identifiers must share the same fitted
    codebooks.  Returning the raw tokens also lets the caller record the exact
    export after the fit.
    """
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    embeddings = embeddings.to(device)
    drq_report = residual_kmeans_refit(model, embeddings, seed=seed)
    final_state = {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }
    torch.save(
        {
            "state_dict": final_state,
            "epoch": epoch,
            "collision": final_collision,
            "selection": "final_epoch",
            "drq": drq_report,
        },
        checkpoint,
    )
    model.eval()
    for layer in model.rq.vq_layers:
        layer._skip_ddp_reduce = True
    try:
        with torch.no_grad():
            raw_tokens = model.get_indices(embeddings, infer_use_sk=False).cpu().numpy().astype(np.int64)
    finally:
        for layer in model.rq.vq_layers:
            layer._skip_ddp_reduce = False
    sid = _extend_collisions(raw_tokens, list(codebook_sizes))
    if len(np.unique(sid, axis=0)) != len(sid):
        raise RuntimeError("RecBole SID extension failed to make item codes unique")
    output_sid.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_sid, sid)
    payload = {str(item_id): [int(value) for value in row]
               for item_id, row in enumerate(sid)}
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return raw_tokens, sid, drq_report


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
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    grad_clip: float,
    audit: dict | None = None,
    audit_batches: int = SCALE_AUDIT_BATCHES,
) -> dict[str, float]:
    """One epoch with one optimizer/scheduler step per mini-batch (Issue #862).

    Stage 1 is the paper's continuous reconstruction; the RQ stack is outside
    the graph.  The audit records the reconstruction gradient norm and checks
    that no RQ parameter receives a gradient or a weight change.
    """
    raw = model.module if isinstance(model, DDP) else model
    model.train()
    core_parameters = _named_parameters(model, CORE_MODULE_PREFIXES) if audit is not None else []
    rq_parameters = _named_parameters(model, RQ_MODULE_PREFIXES)
    if audit is not None:
        audit.setdefault("batches", [])
    audit_left = int(audit_batches) if audit is not None else 0
    totals = {"loss": 0.0, "reconstruction": 0.0}
    steps = 0
    rq_zero_grad = True
    rq_unchanged = True
    for (batch,) in loader:
        batch = batch.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        reconstructed = continuous_reconstruction(raw, batch)
        loss = continuous_reconstruction_loss(reconstructed, batch)
        if not torch.isfinite(loss):
            raise RuntimeError("DRQ VAE loss became non-finite")
        term_norm = None
        if audit_left > 0:
            term_norm = _gradient_norm(loss, core_parameters)
        loss.backward()
        rq_zero_grad = rq_zero_grad and all(
            parameter.grad is None or float(parameter.grad.abs().sum()) == 0.0
            for parameter in rq_parameters)
        before = [parameter.detach().clone() for parameter in rq_parameters]
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()
        rq_unchanged = rq_unchanged and all(
            torch.equal(old, parameter.detach())
            for old, parameter in zip(before, rq_parameters))
        if audit_left > 0:
            audit["batches"].append({
                "step": steps,
                "losses": {"reconstruction": float(loss.detach())},
                "grad_norm": {"reconstruction": float(term_norm or 0.0)},
                "grad_norm_total": float(term_norm or 0.0),
                "grad_norm_share": {"reconstruction": 1.0 if term_norm else 0.0},
                "rq_zero_grad": rq_zero_grad,
                "rq_unchanged": rq_unchanged,
            })
            audit_left -= 1
        totals["loss"] += float(loss.detach())
        totals["reconstruction"] += float(loss.detach())
        steps += 1
    steps = max(steps, 1)
    return {
        "loss": totals["loss"] / steps,
        "reconstruction": totals["reconstruction"] / steps,
        "steps": float(steps),
        "rq_zero_grad": rq_zero_grad,
        "rq_unchanged": rq_unchanged,
    }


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


def main(scale_audit: dict | None = None) -> None:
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
    model = RQVAE(config, in_dim=embeddings.shape[1]).to(device)
    if XAVIER_INIT:
        initialize_tiger_weights(model)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    train_dataset = TensorDataset(train_embeddings)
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
    # Issue #862: the schedule horizon is the paper's 1000-epoch budget times
    # the number of per-batch updates, even in a shorter diagnostic run; the
    # update itself now happens inside the batch loop.
    steps_per_epoch = max(1, len(loader))
    total_steps = max(1, SCHEDULE_EPOCHS * steps_per_epoch)
    warmup_steps = max(0, WARMUP_EPOCHS * steps_per_epoch)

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
        _record(rank, "train_start", epochs=EPOCHS, batch_size_per_rank=BATCH_SIZE_PER_RANK, total_batch_size=BATCH_SIZE_PER_RANK*world_size, lr=LR, weight_decay=WEIGHT_DECAY, hidden_sizes=list(HIDDEN_SIZES), codebook_num=CODEBOOK_NUM, codebook_size=list(CODEBOOK_SIZE), codebook_dim=CODEBOOK_DIM, beta=BETA, vq_type=VQ_TYPE, ema_decay=EMA_DECAY, sk_epsilon=SK_EPSILON, sk_iters=SK_ITERS, pca_dim=PCA_DIM, xavier_init=XAVIER_INIT, warmup_epochs=WARMUP_EPOCHS, gradient_clip_norm=GRADIENT_CLIP_NORM, optimizer=OPTIMIZER, seed=SEED, num_workers=NUM_WORKERS, eval_interval=EVAL_INTERVAL, early_stop="disabled", all_items=len(all_embeddings), train_items=len(train_embeddings), embedding_shape=list(embeddings.shape), world_size=world_size, mechanism="drq_continuous_vae_then_residual_kmeans", contrastive_weight=0.0, source="arXiv:2606.01844v1")

        _record(rank, "train_start_details", steps_per_epoch=steps_per_epoch,
                per_batch_optimizer_step=True, optimizer_steps_per_epoch=steps_per_epoch,
                schedule_epochs=SCHEDULE_EPOCHS, total_steps=total_steps,
                warmup_steps=warmup_steps, scheduler="warmup_linear_per_batch",
                scheduler_step="per_batch", stage1_rq_in_graph=False,
                sigma2_mode="1.0*Var(Z)", paper_codebook_size=4096,
                local_codebook_size=list(CODEBOOK_SIZE))

    # === codebook init: only rank 0 (codebook 不是 DDP 参数, 全 rank 共享) ===
    if rank == 0:
        print("[RecBole RQ-VAE] initializing codebooks with KMeans", flush=True)
    raw_module = model.module if isinstance(model, DDP) else model
    with torch.no_grad():
        raw_module.init_codebook(train_embeddings.to(device))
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
        # Issue #862: one optimizer/scheduler step per mini-batch; the RQ stack
        # stays outside the Stage-1 graph.
        stats = train_epoch(model, loader, optimizer, scheduler, device,
                            GRADIENT_CLIP_NORM,
                            audit=scale_audit if epoch == 1 else None)
        epoch_time_s = round(time.time() - _epoch_t0, 3)

        local = torch.tensor([stats["loss"], stats["reconstruction"]], device=device)
        if world_size > 1:
            dist.all_reduce(local, op=dist.ReduceOp.SUM)
        avg_loss, avg_recon = (float(value) / max(world_size, 1)
                              for value in local.tolist())
        cur_lr = optimizer.param_groups[0]["lr"]

        if rank == 0:
            _record(rank, "train", epoch=epoch, loss=avg_loss, recon=avg_recon,
                    lr=cur_lr, optimizer_steps=stats["steps"],
                    rq_zero_grad=stats["rq_zero_grad"],
                    rq_unchanged=stats["rq_unchanged"],
                    epoch_time_s=epoch_time_s,
                    cumulative_time_s=round(time.time() - _T0, 3))
            print(f"[DRQ-VAE] epoch={epoch} loss={avg_loss:.8f} recon={avg_recon:.8f} "
                  f"lr={cur_lr:.3e} steps={int(stats['steps'])} time={epoch_time_s}s",
                  flush=True)

        # === 非 eval 间隔: eval 分支只记录 collision ===
        if epoch % EVAL_INTERVAL != 0 and epoch != EPOCHS:
            continue

        # === eval 间隔: only rank 0 跑 (避免 4 卡 N× 全集评估) ===
        model.eval()
        # Skip DDP all_reduce inside VQLayer.forward when rank 0 runs eval alone:
        # rank 1-3 are stuck in barrier and won't join, would deadlock.
        for layer in raw_module.rq.vq_layers:
            layer._skip_ddp_reduce = True
        raw_unique = None
        collision_v = None
        try:
            if rank == 0:
                with torch.no_grad():
                    raw_tokens = raw_module.get_indices(
                        all_embeddings.to(device), infer_use_sk=False
                    ).cpu().numpy().astype(np.int64)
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
                    rank, "eval", epoch=epoch, lr=cur_lr,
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
        raw_tokens, sid, _drq_report = save_final_checkpoint_and_export(
            raw_module, all_embeddings, CHECKPOINT, OUTPUT_SID, OUTPUT_JSON,
            codebook_sizes, final_collision, EPOCHS, SEED)
        _record(
            rank, "ckpt_saved", epoch=EPOCHS, path=str(CHECKPOINT),
            reason="final_epoch", collision=final_collision,
            raw_unique=final_raw_unique,
        )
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
