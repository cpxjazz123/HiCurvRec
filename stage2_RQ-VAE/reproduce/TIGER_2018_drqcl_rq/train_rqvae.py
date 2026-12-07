"""DRQ-VAE+CL (arXiv:2606.01844v1): continuous VAE + behavior InfoNCE.

Stage 1 trains the continuous encoder/decoder with
``L = ||x - D(E(x))||^2 + 0.3 * InfoNCE``; the RQ stack and STE are not in the
graph.  Positive pairs are the frozen training split's
``seen_history[-1] -> target`` pairs.  Stage 2 fits the discrete SIDs post hoc
with the DRQ residual K-Means and records Eq. (1) ``O_pi`` / ``K_eff``.

Issue #833 (v2): every optimisation step couples one reconstruction item batch
with one InfoNCE pair batch and updates the optimiser/scheduler; a whole epoch
traverses every pair-loader batch at least once.  The real-entry 1-epoch scale
audit and the 50-100 epoch sentinel live in ``scripts/``.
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
import drqcl


# === Paths (CLAUDE.md 19b0): derived from the repo marker, never absolute ===
ARM_NAME = "TIGER_2018_drqcl_rq"
ARM_VARIANT = "DRQ-VAE+CL"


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
SCHEDULE_EPOCHS     = 1000   # LR/warmup horizon; the 50-100 epoch sentinel keeps the production schedule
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


def steps_per_epoch(item_batches: int, pair_batches: int) -> int:
    """One coupled optimisation step per batch of the longer stream."""
    return max(1, int(item_batches), int(pair_batches))


def cycled_batches(loader):
    """Yield loader batches forever; every loader pass reshuffles when shuffled."""
    while True:
        produced = False
        for batch in loader:
            produced = True
            yield batch
        if not produced:
            raise RuntimeError("training loader produced no batches")


AUDIT_TERMS = ("reconstruction", "contrastive")
CORE_MODULE_PREFIXES = ("encoder.", "decoder.")
SCALE_AUDIT_BATCHES = 5


def _core_parameters(model: nn.Module) -> list[nn.Parameter]:
    raw = model.module if isinstance(model, DDP) else model
    return [
        parameter for name, parameter in raw.named_parameters()
        if parameter.requires_grad and name.startswith(CORE_MODULE_PREFIXES)
    ]


def _gradient_norm(loss: torch.Tensor, parameters: list[nn.Parameter]) -> float:
    grads = torch.autograd.grad(
        loss, parameters, retain_graph=True, allow_unused=True)
    total = 0.0
    for grad in grads:
        if grad is not None:
            total += float(grad.detach().pow(2).sum())
    return math.sqrt(total)


def train_epoch(
    model: nn.Module,
    loader,
    pair_loader,
    all_embeddings: torch.Tensor,
    known_positives: dict[int, set[int]],
    known_matrix: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    grad_clip: float,
    audit: dict | None = None,
    audit_batches: int = SCALE_AUDIT_BATCHES,
) -> dict[str, float]:
    """One epoch with one coupled update per step.

    Each step pairs the next reconstruction item batch with the next InfoNCE
    pair batch, ``total = reconstruction + 0.3 * InfoNCE``; the optimiser and
    scheduler advance on that step.  ``steps_per_epoch(len(loader),
    len(pair_loader))`` steps consume every pair-loader batch exactly once and
    cycle the item stream.  ``audit`` collects the terms' gradient norms on
    encoder/decoder for the first ``audit_batches`` steps (Issue #833).
    """
    model.train()
    steps = steps_per_epoch(len(loader), len(pair_loader))
    core_parameters = _core_parameters(model) if audit is not None else []
    if audit is not None:
        audit.setdefault("batches", [])
    audit_left = int(audit_batches) if audit is not None else 0
    item_batches = cycled_batches(loader)
    pair_batches = cycled_batches(pair_loader)
    totals = {"loss": 0.0, "reconstruction": 0.0, "contrastive": 0.0, "infonce": 0.0}
    for step in range(steps):
        (batch,) = next(item_batches)
        anchor_ids, positive_ids = next(pair_batches)
        batch = batch.to(device, non_blocking=True)
        anchor_ids = anchor_ids.to(device, non_blocking=True)
        positive_ids = positive_ids.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        reconstructed, _ = model(batch, continuous=True)
        reconstruction = continuous_reconstruction_loss(reconstructed, batch)
        anchor_z = model(all_embeddings[anchor_ids], continuous=True)[1]
        positive_z = model(all_embeddings[positive_ids], continuous=True)[1]
        infonce = drqcl.info_nce(
            anchor_z, positive_z, anchor_ids, positive_ids, known_positives,
            temperature=drqcl.TEMPERATURE, known_matrix=known_matrix,
        )
        contrastive = drqcl.LAMBDA * infonce
        total = reconstruction + contrastive
        if not torch.isfinite(total):
            raise RuntimeError("DRQCL loss became non-finite")
        if audit_left > 0:
            terms = {
                "reconstruction": reconstruction,
                "contrastive": contrastive,
            }
            term_norms = {
                name: _gradient_norm(terms[name], core_parameters)
                for name in AUDIT_TERMS
            }
            total_norm = _gradient_norm(total, core_parameters)
            audit["batches"].append({
                "step": step,
                "losses": {name: float(terms[name].detach()) for name in AUDIT_TERMS},
                "infonce": float(infonce.detach()),
                "grad_norm": term_norms,
                "grad_norm_total": total_norm,
                "grad_norm_share": {
                    name: (term_norms[name] / total_norm if total_norm > 0 else 0.0)
                    for name in AUDIT_TERMS
                },
            })
            audit_left -= 1
        total.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()
        totals["loss"] += float(total.detach())
        totals["reconstruction"] += float(reconstruction.detach())
        totals["contrastive"] += float(contrastive.detach())
        totals["infonce"] += float(infonce.detach())
    return {
        "loss": totals["loss"] / steps,
        "reconstruction": totals["reconstruction"] / steps,
        "contrastive": totals["contrastive"] / steps,
        "infonce": totals["infonce"] / steps,
        "steps": float(steps),
    }


def save_final_checkpoint_and_export(model, embeddings, checkpoint, output_sid,
                                     output_json, codebook_sizes,
                                     epoch, seed):
    """Fit the residual codebooks, then save the endpoint and export its SID.

    The checkpoint and the exported identifiers must share the same fitted
    codebooks.  The collision recorded in the checkpoint is the one of the
    post-refit tokens (the pre-refit epoch evaluation is not the export), and
    the fourth return value lets the caller record the same number.
    """
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    embeddings = embeddings.to(device)
    drq_report = residual_kmeans_refit(model, embeddings, seed=seed)
    drq_report["diagnostics"] = drqcl.codebook_diagnostics(model, embeddings)
    model.eval()
    for layer in model.rq.vq_layers:
        layer._skip_ddp_reduce = True
    try:
        with torch.no_grad():
            raw_tokens = model.get_indices(embeddings, infer_use_sk=False).cpu().numpy().astype(np.int64)
    finally:
        for layer in model.rq.vq_layers:
            layer._skip_ddp_reduce = False
    raw_collision = float(1.0 - len(np.unique(raw_tokens, axis=0)) / len(raw_tokens))
    final_state = {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }
    torch.save(
        {
            "state_dict": final_state,
            "epoch": epoch,
            "collision": raw_collision,
            "selection": "final_epoch",
            "drq": drq_report,
        },
        checkpoint,
    )
    sid = _extend_collisions(raw_tokens, list(codebook_sizes))
    if len(np.unique(sid, axis=0)) != len(sid):
        raise RuntimeError("RecBole SID extension failed to make item codes unique")
    output_sid.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_sid, sid)
    payload = {str(item_id): [int(value) for value in row]
               for item_id, row in enumerate(sid)}
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return raw_tokens, sid, drq_report, raw_collision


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
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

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

    positive_pairs = drqcl.build_positive_pairs(train_frame)
    known_positives = drqcl.positive_map(positive_pairs)
    known_matrix = drqcl.build_known_matrix(len(all_embeddings), positive_pairs).to(device)
    pair_dataset = TensorDataset(
        torch.tensor([pair[0] for pair in positive_pairs], dtype=torch.long),
        torch.tensor([pair[1] for pair in positive_pairs], dtype=torch.long),
    )
    # Issue #833: keep the tail pair batch; dropping it would skip 764
    # co-occurrence pairs per epoch.  DDP pads the sampler instead.
    pair_sampler = DistributedSampler(
        pair_dataset, num_replicas=world_size, rank=rank,
        shuffle=True, seed=SEED, drop_last=False) if world_size > 1 else None
    pair_loader = DataLoader(
        pair_dataset,
        batch_size=BATCH_SIZE_PER_RANK,
        shuffle=(pair_sampler is None),
        sampler=pair_sampler,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
        drop_last=False,
        persistent_workers=False,
    )

    if OPTIMIZER.lower() == "adagrad":
        optimizer = torch.optim.Adagrad(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    # Issue #833: per-batch updates.  The LR/warmup horizon is the production
    # SCHEDULE_EPOCHS at this run's coupled-step count, so the 100-epoch
    # sentinel sees the exact schedule of the 1000-epoch formal run.
    steps = steps_per_epoch(len(loader), len(pair_loader))
    total_steps = max(1, SCHEDULE_EPOCHS * steps)
    warmup_steps = max(0, WARMUP_EPOCHS * steps)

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
        _record(rank, "train_start", epochs=EPOCHS, batch_size_per_rank=BATCH_SIZE_PER_RANK, total_batch_size=BATCH_SIZE_PER_RANK*world_size, lr=LR, weight_decay=WEIGHT_DECAY, hidden_sizes=list(HIDDEN_SIZES), codebook_num=CODEBOOK_NUM, codebook_size=list(CODEBOOK_SIZE), codebook_dim=CODEBOOK_DIM, beta=BETA, vq_type=VQ_TYPE, ema_decay=EMA_DECAY, sk_epsilon=SK_EPSILON, sk_iters=SK_ITERS, pca_dim=PCA_DIM, xavier_init=XAVIER_INIT, warmup_epochs=WARMUP_EPOCHS, gradient_clip_norm=GRADIENT_CLIP_NORM, optimizer=OPTIMIZER, seed=SEED, num_workers=NUM_WORKERS, eval_interval=EVAL_INTERVAL, early_stop="disabled", all_items=len(all_embeddings), train_items=len(train_embeddings), embedding_shape=list(embeddings.shape), world_size=world_size, mechanism="drq_vae_cl", contrastive_weight=0.3, source="arXiv:2606.01844v1")

    # === codebook init: only rank 0 (codebook 不是 DDP 参数, 全 rank 共享) ===
    if rank == 0:
        print("[RecBole RQ-VAE] initializing codebooks with KMeans", flush=True)
        _record(rank, "train_start_details", per_batch_optimizer_step=True,
                steps_per_epoch=steps, schedule_epochs=SCHEDULE_EPOCHS,
                item_batches=len(loader), pair_batches=len(pair_loader),
                schedule_total_steps=total_steps, schedule_warmup_steps=warmup_steps)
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

    all_embeddings_device = all_embeddings.to(device)
    for epoch in range(1, EPOCHS + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch - 1)
        if pair_sampler is not None:
            pair_sampler.set_epoch(epoch - 1)
        _epoch_t0 = time.time()
        stats = train_epoch(
            model, loader, pair_loader, all_embeddings_device,
            known_positives, known_matrix, optimizer, scheduler, device,
            GRADIENT_CLIP_NORM, audit=scale_audit if epoch == 1 else None,
        )
        epoch_time_s = round(time.time() - _epoch_t0, 3)
        local = torch.tensor(
            [stats["loss"], stats["reconstruction"], stats["infonce"]],
            dtype=torch.float64, device=device,
        )
        if world_size > 1:
            dist.all_reduce(local, op=dist.ReduceOp.SUM)
            local /= world_size
        avg_loss, avg_recon, avg_contrastive = (float(value) for value in local)
        cur_lr = optimizer.param_groups[0]["lr"]

        # === 非 eval 间隔: 只 log train 行 ===
        if epoch % EVAL_INTERVAL != 0 and epoch != EPOCHS:
            if rank == 0:
                print(f"[DRQCL] epoch={epoch} loss={avg_loss:.8f} recon={avg_recon:.8f} infonce={avg_contrastive:.6f} lr={cur_lr:.3e} time={epoch_time_s}s", flush=True)
                _record(rank, "train", epoch=epoch, loss=avg_loss, recon=avg_recon,
                        contrastive=avg_contrastive, contrastive_weight=drqcl.LAMBDA,
                        lr=cur_lr, epoch_time_s=epoch_time_s, cumulative_time_s=round(time.time() - _T0, 3))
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
                        all_embeddings_device, infer_use_sk=False
                    ).cpu().numpy().astype(np.int64)
                raw_unique = int(len(np.unique(raw_tokens, axis=0)))
                collision_v = 1.0 - raw_unique / len(raw_tokens)
                dynamics = drqcl.codebook_diagnostics(raw_module, all_embeddings_device)
                final_collision = collision_v
                final_raw_unique = raw_unique
                print(
                    f"[RQ-VAE] epoch={epoch} loss={avg_loss:.8f} recon={avg_recon:.8f} "
                    f"infonce={avg_contrastive:.6f} lr={cur_lr:.3e} "
                    f"raw_unique={raw_unique}/{len(raw_tokens)} "
                    f"collision={collision_v:.6f} time={epoch_time_s}s",
                    flush=True,
                )
                _record(
                    rank, "train", epoch=epoch, loss=avg_loss, recon=avg_recon,
                    contrastive=avg_contrastive, contrastive_weight=drqcl.LAMBDA,
                    lr=cur_lr, epoch_time_s=epoch_time_s,
                    cumulative_time_s=round(time.time() - _T0, 3),
                    raw_unique=raw_unique, raw_total=len(raw_tokens), collision=collision_v,
                    dynamics=dynamics,
                )
        finally:
            for layer in raw_module.rq.vq_layers:
                layer._skip_ddp_reduce = False
        if world_size > 1:
            dist.barrier()

    # === 训练结束: only rank 0 保存终点 checkpoint 并导出 SID ===
    # Stage3 只接受训练终点权重；不保留任何中间或"最优 collision"快照。
    if rank == 0:
        raw_tokens, sid, _drq_report, export_collision = save_final_checkpoint_and_export(
            raw_module, all_embeddings, CHECKPOINT, OUTPUT_SID, OUTPUT_JSON,
            codebook_sizes, EPOCHS, SEED)
        final_collision = export_collision
        final_raw_unique = int(len(np.unique(raw_tokens, axis=0)))
        _record(
            rank, "ckpt_saved", epoch=EPOCHS, path=str(CHECKPOINT),
            reason="final_epoch", collision=final_collision,
            raw_unique=final_raw_unique,
        )
        print(f"[RecBole RQ-VAE] exported raw_shape={raw_tokens.shape} sid_shape={sid.shape} unique={len(np.unique(sid, axis=0))} -> {OUTPUT_SID}", flush=True)
        _record(rank, "train_end", total_wall_time_s=round(time.time() - _T0, 3), final_collision=final_collision, checkpoint_selection="final_epoch", sid_shape=list(sid.shape), output_sid=str(OUTPUT_SID), output_json=str(OUTPUT_JSON), unique_after_extend=len(np.unique(sid, axis=0)), drq_diagnostics=_drq_report.get("diagnostics"))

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
