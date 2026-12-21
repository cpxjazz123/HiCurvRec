"""TIGER + MotifGraphSID stop-gradient prototype hyperbolic view fusion (v25).

The four MotifGraphSID motif diffusion views are projected and fused by per-item
masked attention; view projections and attention scorers are trained directly
under self-excluded negative Lorentz hyperbolic-distance next-item ranking
against stop-gradient catalog prototypes taken from the current fused item
directions (stop-gradient prototype-aligned hyperbolic motif-view fusion).
The research builder exports the learned unit-norm fused tangent directions as
fixed target vectors that supervise the linear readout g on the cumulative
hard-quantized vector qbar via Huber loss. This trainer only loads the
hash-bound target and optimises the RQ-VAE together with the readout.

Everything the frozen baseline fixes stays fixed: 1000 epochs, the deduplicated
item batch, AdamW warmup + linear decay, three 256-code books of dimension 32,
seed 42, KMeans `random_state=42`, public L1/L2 argmin and last-level Sinkhorn,
and the SID export.  The readout is training-only and is not saved in the
RQ-VAE checkpoint or read by the exporter.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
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
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset, DistributedSampler

from distances import build_distance
from losses import build_loss
from model import RQVAE
from train_config import load_train_config
from motifgraphsid import (
    COORD_DIM,
    HUBER_DELTA,
    TARGET_REL,
    HyperbolicTarget,
    build_readout,
    active_prototype_residual_unit_shell_hyperbolic_structure_distillation_loss,
)


# === Paths (CLAUDE.md 19b0): derived from the repo marker, never absolute ===
ARM_NAME = "TIGER_2018_motifgraphsid_v68_hyperbolic_rq"
if ARM_NAME != "TIGER_2018_motifgraphsid_v68_hyperbolic_rq":
    raise RuntimeError(
        f"only the 'TIGER_2018_motifgraphsid_v68_hyperbolic_rq' mechanism may run in this tree; got {ARM_NAME!r}"
    )
ARM_VARIANT = "R48C0A"


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if all((candidate / marker).is_dir() for marker in ("stage2_RQ-VAE", "results")) and \
                (candidate / "stage2_RQ-VAE" / "baseline").is_dir() and \
                (candidate / "stage1_GeneEmbedding" / "output_2018" / "sentence_t5.npy").is_file():
            return candidate
    raise FileNotFoundError("no repository root above this tree holds stage2_RQ-VAE/baseline, results and stage1_GeneEmbedding/output_2018")


REPO_ROOT = _repo_root()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _state_dict_sha256(state: dict) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name]
        digest.update(name.encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(str(value.dtype).encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()
RESULT_DIR = REPO_ROOT / "results" / "stage2_RQ-VAE" / ARM_NAME
EMBEDDING_FILE = REPO_ROOT / "stage1_GeneEmbedding" / "output_2018" / "sentence_t5.npy"
TRAIN_FILE = REPO_ROOT / "results" / "stage0_build_parquet_2018" / "train.parquet"
OUTPUT_SID = RESULT_DIR / "sids_for_hgrec.npy"
OUTPUT_JSON = RESULT_DIR / "item_sids.json"
CHECKPOINT = RESULT_DIR / "rqvae_best.pth"
LOG_DIR = RESULT_DIR / "logs"
MOTIF_TARGET = REPO_ROOT.joinpath(*TARGET_REL)
METRICS_PATH = LOG_DIR / "training_metrics.jsonl"


# === 超参来自 config/train_config.json（严格校验：缺键/多键/类型/范围）===
# Framework-owned hyperparameters stay in the JSON config beside the trainer;
# the mechanism constants below are the only additions owned by this candidate.
CONFIG_FILE = Path(__file__).resolve().with_name("config") / "train_config.json"
CONFIG = load_train_config(CONFIG_FILE)
CRITERION = build_loss(CONFIG)
DISTANCE = build_distance(CONFIG)
EPOCHS              = CONFIG.EPOCHS
BATCH_SIZE_PER_RANK = CONFIG.BATCH_SIZE_PER_RANK
GLOBAL_BATCH_SIZE   = 16384  # baseline four-rank global batch (4096 x 4 ranks)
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
# === Mechanism: MotifGraphSID structural-coordinate readout ===
# Paper equation: L = L_RQ + lambda / |V_ctx| sum Huber(g(qbar_i), z_i^fixed).
# lambda=0.05, Huber delta=1.0 (fixed constants; no ablation / no tuning per 19g).
STRUCTURE_ENABLED         = True
STRUCTURE_WEIGHT          = 0.05
STRUCTURE_HUBER_DELTA     = HUBER_DELTA
STRUCTURE_COORD_DIM       = COORD_DIM
STRUCTURE_SPACE           = "hyperbolic_tangent"
STRUCTURE_SEED            = 42
# CLAUDE.md §2: Stage2 不设任何 early-stop — 固定跑满 EPOCHS,
# 候选是否采用完全交由下游 stage3 test_R@10 裁决.
# 保留最后一次快照仅作为导出用.


# === Single-card launch contract (issue #378 freezes this layout) ===
SINGLE_GPU_ENV = "GENREC_SINGLE_GPU"


def accumulation_steps(world_size: int) -> int:
    """Micro-batches per optimizer step so every layout keeps the global 4096 (issue #940)."""
    world = max(1, int(world_size))
    local = BATCH_SIZE_PER_RANK * world
    if GLOBAL_BATCH_SIZE % local != 0:
        raise ValueError("global batch is not divisible by the local batch")
    return max(1, GLOBAL_BATCH_SIZE // local)


def optimizer_step_due(batch_index: int, num_batches: int, accumulation: int) -> bool:
    """True on the last micro-batch of each accumulation window (and the remainder)."""
    step = int(batch_index) + 1
    return step % int(accumulation) == 0 or step == int(num_batches)

_LAUNCHER = {
    "script":      os.path.abspath(__file__),
    "log":         str(LOG_DIR / "train_migrated.log"),
    "single_visible_dev": "0",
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


def structure_weight(epoch: int) -> float:
    """Fixed MotifGraphSID Huber weight (constant over the 1000-epoch budget)."""
    del epoch
    return float(STRUCTURE_WEIGHT) if STRUCTURE_ENABLED else 0.0


def resolve_single_gpu() -> bool:
    """Use one card only when forced or when the host has exactly one visible card."""
    forced = os.environ.get(SINGLE_GPU_ENV)
    if forced is not None and forced.strip() not in ("", "0", "false", "False"):
        if torch.cuda.device_count() < 1:
            raise RuntimeError("single-card Stage2 requested but no CUDA device is visible")
        return True
    if int(os.environ.get("RANK", -1)) >= 0:
        return False
    visible = int(torch.cuda.device_count())
    if visible == 1:
        return True
    if visible >= 4:
        return False
    raise RuntimeError(
        f"Stage2 needs one or four visible cards; found {visible}; pin CUDA_VISIBLE_DEVICES"
    )


def level_occupancy(tokens: np.ndarray) -> dict[str, int]:
    """Per-level unique codes and maximum bucket for the exported hard tokens."""
    tokens = np.asarray(tokens, dtype=np.int64)
    if tokens.ndim != 2 or tokens.shape[1] < 3:
        raise ValueError("tokens must have at least the three public levels")
    out: dict[str, int] = {}
    for level in range(3):
        counts = np.bincount(tokens[:, level], minlength=int(CODEBOOK_SIZE[level]))
        out[f"l{level + 1}_unique"] = int((counts > 0).sum())
        out[f"l{level + 1}_max_bucket"] = int(counts.max())
    return out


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
    # === LAYOUT: four ranks when the host offers four cards, one only when forced/one card ===
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    single = resolve_single_gpu()
    if single:
        rank, world_size, local_rank = 0, 1, 0
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print("[single card] one process, the historical global batch", flush=True)
    else:
        if int(os.environ.get("RANK", -1)) < 0:
            raise RuntimeError("Stage2 four-card layout must be launched by launcher.launch/torchrun")
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")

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

    target = HyperbolicTarget(MOTIF_TARGET)
    if target.seed != STRUCTURE_SEED or target.coord_dim != STRUCTURE_COORD_DIM:
        raise ValueError("MotifGraphSID target seed/coordinate dimension disagrees with contract")
    if target.target_space != STRUCTURE_SPACE:
        raise ValueError("MotifGraphSID target space disagrees with contract")
    target_coords, target_valid = target.tensors(device)
    head = build_readout(CODEBOOK_DIM, STRUCTURE_COORD_DIM).to(device)
    if world_size > 1:
        # The head is outside the model DDP wrapper; make every rank start from
        # rank 0's parameters, then average its gradients before each step.
        for parameter in head.parameters():
            dist.broadcast(parameter.data, 0)

    # The item ids travel with the embeddings so the readout can index the
    # frozen per-item target without assuming that train_ids is 0..N-1.
    train_dataset = TensorDataset(train_embeddings, torch.from_numpy(train_ids.astype(np.int64)))
    train_sampler = (
        DistributedSampler(train_dataset, num_replicas=world_size, rank=rank,
                           shuffle=True, seed=SEED, drop_last=False)
        if world_size > 1 else None
    )
    loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE_PER_RANK,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
        persistent_workers=False,  # 2026-09-24: 关闭避免每个 epoch 都 fork 一次
    )
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank,
                    find_unused_parameters=False)
    raw_module = model.module if isinstance(model, DDP) else model

    if OPTIMIZER.lower() == "adagrad":
        optimizer = torch.optim.Adagrad(
            list(model.parameters()) + list(head.parameters()), lr=LR, weight_decay=WEIGHT_DECAY
        )
    else:
        optimizer = torch.optim.AdamW(
            list(model.parameters()) + list(head.parameters()), lr=LR, weight_decay=WEIGHT_DECAY
        )
    total_steps = max(1, EPOCHS)
    warmup_steps = max(0, WARMUP_EPOCHS)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if total_steps <= warmup_steps:
            return 1.0
        return max(0.0, float(total_steps - step) / float(total_steps - warmup_steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    print(
        f"[RecBole RQ-VAE] device={device} all_items={len(all_embeddings)} "
        f"train_items={len(train_embeddings)} world_size={world_size}",
        flush=True,
    )
    accumulation = accumulation_steps(world_size)
    global_batch = BATCH_SIZE_PER_RANK * world_size * accumulation
    print(
        f"[RecBole RQ-VAE] config: epochs={EPOCHS} batch_size_per_rank={BATCH_SIZE_PER_RANK} "
        f"accumulation_steps={accumulation} global_batch={global_batch} lr={LR}",
        flush=True,
    )
    _record(
        rank, "train_start", epochs=EPOCHS, batch_size_per_rank=BATCH_SIZE_PER_RANK,
        local_batch_size=BATCH_SIZE_PER_RANK, gradient_accumulation_steps=accumulation,
        total_batch_size=global_batch,
        global_batch_size=global_batch, lr=LR, weight_decay=WEIGHT_DECAY,
        hidden_sizes=list(HIDDEN_SIZES), codebook_num=CODEBOOK_NUM,
        codebook_size=list(CODEBOOK_SIZE), codebook_dim=CODEBOOK_DIM, beta=BETA,
        vq_type=VQ_TYPE, ema_decay=EMA_DECAY, sk_epsilon=SK_EPSILON, sk_iters=SK_ITERS,
        pca_dim=PCA_DIM, xavier_init=XAVIER_INIT, warmup_epochs=WARMUP_EPOCHS,
        gradient_clip_norm=GRADIENT_CLIP_NORM, optimizer=OPTIMIZER, seed=SEED,
        num_workers=NUM_WORKERS, eval_interval=EVAL_INTERVAL, early_stop="disabled",
        all_items=len(all_embeddings), train_items=len(train_embeddings),
        embedding_shape=list(embeddings.shape), world_size=world_size, single_card=single,
        config_sha256=CONFIG.sha256, config_path=CONFIG.path,
        mechanism="motifgraphsid_hyperbolic_view_fusion_attention_weighted_reverse_consensus_active_bucket_prototype_residual_unit_shell_hyperbolic_l1_preserving_readout_distillation",
        structure_enabled=STRUCTURE_ENABLED, structure_weight=STRUCTURE_WEIGHT,
        structure_huber_delta=STRUCTURE_HUBER_DELTA,
        structure_coord_dim=STRUCTURE_COORD_DIM,
        structure_space=STRUCTURE_SPACE, structure_seed=STRUCTURE_SEED,
        target_curvature=target.curvature,
        target_base_sha256=target.base_target_sha256,
        target_base_digest=target.base_target_digest,
        target_path=str(target.path), target_digest=target.digest,
        target_coverage=target.coverage, target_fusion_epochs=target.fusion_epochs,
        target_fusion_batch_size=target.fusion_batch_size,
        target_event_count=target.event_count, target_catalog_size=target.catalog_size,
        target_second_order=target.second_order,
    )

    print("[RecBole RQ-VAE] initializing codebooks with KMeans", flush=True)
    with torch.no_grad():
        raw_module.init_codebook(train_embeddings.to(device))
    if world_size > 1:
        dist.barrier()

    # Stage3 only consumes the final-epoch weights, so tracking the best
    # collision across epochs would be misleading; keep the last evaluation.
    final_collision = float("inf")
    final_raw_unique = 0
    final_occupancy: dict[str, int] = {}
    codebook_sizes = list(config.codebook_size)

    for epoch in range(1, EPOCHS + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch - 1)
        model.train()
        head.train()
        losses: list[float] = []
        recons: list[float] = []
        structure_losses: list[float] = []
        structure_valid_rows: list[int] = []
        epoch_weight = structure_weight(epoch)
        _epoch_t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        num_batches = len(loader)
        for step_index, (batch, ids) in enumerate(loader):
            batch = batch.to(device, non_blocking=True)
            ids = ids.to(device, non_blocking=True)
            if epoch_weight > 0.0:
                reconstructed, quant_parts, _, tokens, quantized, quantized_levels = model(
                    batch, return_quantized=True, return_levels=True
                )
            else:
                reconstructed, quant_parts, _, _ = model(batch)
            loss, components = CRITERION(reconstructed, batch, quant_parts)
            recon_loss = components["reconstruction"]
            total = loss
            if epoch_weight > 0.0:
                aux = active_prototype_residual_unit_shell_hyperbolic_structure_distillation_loss(
                    head, quantized_levels, quantized,
                    target_coords[ids], target_valid[ids],
                    level1_codebook_embeddings=raw_module.rq.vq_layers[0].embed.weight,
                    level1_tokens=tokens[:, 0],
                    weight=epoch_weight, eps=1e-6,
                )
                total = loss + aux
                structure_losses.append(float(aux.detach()))
                structure_valid_rows.append(int(target_valid[ids].sum().item()))
            if not torch.isfinite(total):
                raise RuntimeError(f"RQ-VAE loss became non-finite at epoch {epoch}")
            (total / accumulation).backward()
            losses.append(float(loss.detach()))
            recons.append(float(recon_loss.detach()))
            if optimizer_step_due(step_index, num_batches, accumulation):
                if world_size > 1:
                    for parameter in head.parameters():
                        if parameter.grad is not None:
                            dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
                            parameter.grad /= world_size
                if GRADIENT_CLIP_NORM > 0:
                    torch.nn.utils.clip_grad_norm_(
                        list(model.parameters()) + list(head.parameters()), GRADIENT_CLIP_NORM
                    )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        epoch_time_s = round(time.time() - _epoch_t0, 3)

        avg_loss = float(np.mean(losses)) if losses else 0.0
        avg_recon = float(np.mean(recons)) if recons else 0.0
        avg_structure = float(np.mean(structure_losses)) if structure_losses else 0.0
        avg_structure_valid = float(np.mean(structure_valid_rows)) if structure_valid_rows else 0.0
        if world_size > 1:
            stats = torch.tensor([avg_loss, avg_recon, avg_structure, avg_structure_valid],
                                 dtype=torch.float64, device=device)
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            stats /= world_size
            avg_loss, avg_recon, avg_structure, avg_structure_valid = [float(value) for value in stats.tolist()]
        cur_lr = optimizer.param_groups[0]["lr"]

        if epoch % EVAL_INTERVAL != 0 and epoch != EPOCHS:
            print(
                f"[RQ-VAE] epoch={epoch} loss={avg_loss:.8f} recon={avg_recon:.8f} "
                f"structure={avg_structure:.6f} w={epoch_weight:.4f} valid={avg_structure_valid:.0f} "
                f"lr={cur_lr:.3e} time={epoch_time_s}s",
                flush=True,
            )
            _record(
                rank, "train", epoch=epoch, loss=avg_loss, recon=avg_recon,
                structure_loss=avg_structure, structure_weight=epoch_weight,
                structure_valid_rows=avg_structure_valid, structure_coverage=target.coverage,
                lr=cur_lr, epoch_time_s=epoch_time_s,
                cumulative_time_s=round(time.time() - _T0, 3),
            )
            continue

        model.eval()
        if rank == 0:
            for layer in raw_module.rq.vq_layers:
                layer._skip_ddp_reduce = True
            try:
                with torch.no_grad():
                    raw_tokens = raw_module.get_indices(
                        all_embeddings.to(device), infer_use_sk=False
                    ).cpu().numpy().astype(np.int64)
            finally:
                for layer in raw_module.rq.vq_layers:
                    layer._skip_ddp_reduce = False
            raw_unique = int(len(np.unique(raw_tokens, axis=0)))
            collision_v = 1.0 - raw_unique / len(raw_tokens)
            final_collision = collision_v
            final_raw_unique = raw_unique
            final_occupancy = level_occupancy(raw_tokens)
            print(
                f"[RQ-VAE] epoch={epoch} loss={avg_loss:.8f} recon={avg_recon:.8f} "
                f"structure={avg_structure:.6f} w={epoch_weight:.4f} lr={cur_lr:.3e} "
                f"raw_unique={raw_unique}/{len(raw_tokens)} collision={collision_v:.6f} "
                f"coverage={target.coverage:.6f} occupancy={final_occupancy} time={epoch_time_s}s",
                flush=True,
            )
            _record(
                rank, "train", epoch=epoch, loss=avg_loss, recon=avg_recon,
                structure_loss=avg_structure, structure_weight=epoch_weight,
                structure_valid_rows=avg_structure_valid, structure_coverage=target.coverage,
                lr=cur_lr, epoch_time_s=epoch_time_s,
                cumulative_time_s=round(time.time() - _T0, 3),
                raw_unique=raw_unique, raw_total=len(raw_tokens), collision=collision_v,
                **final_occupancy,
            )
        if world_size > 1:
            dist.barrier()

    # === 训练结束: save the endpoint checkpoint and export the SID ===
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
        result_dir = Path(RESULT_DIR)
        raw_module.eval()
        head.eval()
        audit_ids = torch.from_numpy(train_ids.astype(np.int64)).to(device)
        for layer in raw_module.rq.vq_layers:
            layer._skip_ddp_reduce = True
        try:
            with torch.no_grad():
                _, _, _, audit_tokens, audit_quantized, audit_levels = raw_module(
                    all_embeddings[audit_ids.cpu()].to(device),
                    return_quantized=True, return_levels=True,
                )
                audit_loss = active_prototype_residual_unit_shell_hyperbolic_structure_distillation_loss(
                    head, audit_levels, audit_quantized,
                    target_coords[audit_ids], target_valid[audit_ids],
                    level1_codebook_embeddings=raw_module.rq.vq_layers[0].embed.weight,
                    level1_tokens=audit_tokens[:, 0],
                    weight=1.0, eps=1e-6,
                )
                swapped = target_coords[audit_ids].clone()
                valid_rows = torch.where(target_valid[audit_ids])[0]
                if int(valid_rows.numel()) > 0:
                    swapped[int(valid_rows[0])] = swapped[int(valid_rows[0])] + 1.0
                audit_swap = active_prototype_residual_unit_shell_hyperbolic_structure_distillation_loss(
                    head, audit_levels, audit_quantized, swapped,
                    target_valid[audit_ids],
                    level1_codebook_embeddings=raw_module.rq.vq_layers[0].embed.weight,
                    level1_tokens=audit_tokens[:, 0],
                    weight=1.0, eps=1e-6,
                )
        finally:
            for layer in raw_module.rq.vq_layers:
                layer._skip_ddp_reduce = False
        head_path = result_dir / "motifgraphsid_head.pth"
        head_meta_path = result_dir / "motifgraphsid_head.json"
        torch.save(
            {
                "state_dict": {name: value.detach().cpu().clone()
                               for name, value in head.state_dict().items()},
                "input_dim": CODEBOOK_DIM,
                "output_dim": STRUCTURE_COORD_DIM,
                "epoch": EPOCHS,
                "selection": "final_epoch",
                "target_path": str(target.path),
                "target_sha256": _sha256_file(target.path),
                "target_digest": target.digest,
                "rqvae_checkpoint": str(CHECKPOINT),
                "rqvae_checkpoint_sha256": _sha256_file(CHECKPOINT),
                "run_id": globals().get("RUN_ID"),
            },
            head_path,
        )
        head_meta = {
            "schema": "genrec.motifgraphsid.head/1",
            "head": str(head_path),
            "head_sha256": _sha256_file(head_path),
            "input_dim": CODEBOOK_DIM,
            "output_dim": STRUCTURE_COORD_DIM,
            "epoch": EPOCHS,
            "run_id": globals().get("RUN_ID"),
            "target_path": str(target.path),
            "target_sha256": _sha256_file(target.path),
            "target_digest": target.digest,
            "target_space": target.target_space,
            "target_curvature": target.curvature,
            "target_coverage": target.coverage,
            "rqvae_checkpoint": str(CHECKPOINT),
            "rqvae_checkpoint_sha256": _sha256_file(CHECKPOINT),
            "rqvae_state_dict_sha256": _state_dict_sha256(final_state),
            "audit_rows": int(audit_ids.numel()),
            "audit_loss": float(audit_loss.detach()),
            "audit_swap_delta": float((audit_swap - audit_loss).detach()),
        }
        head_meta_path.write_text(json.dumps(head_meta, indent=2), encoding="utf-8")
        _record(rank, "head_saved", epoch=EPOCHS, path=str(head_path),
                head_sha256=head_meta["head_sha256"],
                rqvae_checkpoint_sha256=head_meta["rqvae_checkpoint_sha256"],
                target_digest=target.digest, audit_loss=head_meta["audit_loss"],
                audit_swap_delta=head_meta["audit_swap_delta"])
        raw_module.eval()
        for layer in raw_module.rq.vq_layers:
            layer._skip_ddp_reduce = True
        try:
            with torch.no_grad():
                raw_tokens = raw_module.get_indices(
                    all_embeddings.to(device), infer_use_sk=False
                ).cpu().numpy().astype(np.int64)
        finally:
            for layer in raw_module.rq.vq_layers:
                layer._skip_ddp_reduce = False
        sid = _extend_collisions(raw_tokens, codebook_sizes)
        if len(np.unique(sid, axis=0)) != len(sid):
            raise RuntimeError("RecBole SID extension failed to make item codes unique")
        occupancy = level_occupancy(raw_tokens)
        OUTPUT_SID.parent.mkdir(parents=True, exist_ok=True)
        np.save(OUTPUT_SID, sid)
        payload = {str(item_id): [int(value) for value in row] for item_id, row in enumerate(sid)}
        OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        summary = {
            "arm": ARM_NAME,
            "mechanism": "motifgraphsid_hyperbolic_view_fusion_attention_weighted_reverse_consensus_active_bucket_prototype_residual_unit_shell_hyperbolic_l1_preserving_readout_distillation",
            "epochs": EPOCHS,
            "world_size": world_size,
            "single_card": single,
            "target_path": str(target.path),
            "target_digest": target.digest,
            "target_space": target.target_space,
            "target_curvature": target.curvature,
            "target_coverage": target.coverage,
            "raw_shape": list(raw_tokens.shape),
            "sid_shape": list(sid.shape),
            "collision": final_collision,
            "raw_unique": final_raw_unique,
            "raw_total": int(len(raw_tokens)),
            "occupancy": occupancy,
            "unique_after_extend": int(len(np.unique(sid, axis=0))),
            "head_checkpoint": str(head_path),
            "head_sha256": head_meta["head_sha256"],
            "head_meta": str(head_meta_path),
            "audit_loss": head_meta["audit_loss"],
            "audit_swap_delta": head_meta["audit_swap_delta"],
        }
        (RESULT_DIR / "motifgraphsid_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(
            f"[RecBole RQ-VAE] exported raw_shape={raw_tokens.shape} sid_shape={sid.shape} "
            f"unique={len(np.unique(sid, axis=0))} occupancy={occupancy} -> {OUTPUT_SID}",
            flush=True,
        )
        _record(
            rank, "train_end", total_wall_time_s=round(time.time() - _T0, 3),
            final_collision=final_collision, checkpoint_selection="final_epoch",
            sid_shape=list(sid.shape), output_sid=str(OUTPUT_SID),
            output_json=str(OUTPUT_JSON), unique_after_extend=len(np.unique(sid, axis=0)),
            target_digest=target.digest, target_coverage=target.coverage,
            head_sha256=head_meta["head_sha256"],
            rqvae_checkpoint_sha256=head_meta["rqvae_checkpoint_sha256"],
            audit_loss=head_meta["audit_loss"], audit_swap_delta=head_meta["audit_swap_delta"],
            **occupancy,
        )
    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


def _launch_via_torchrun() -> None:
    """Child ranks return; single-card hosts enter main; four-card hosts use launcher.launch."""
    if int(os.environ.get("RANK", -1)) >= 0:
        return
    if resolve_single_gpu():
        os.environ[SINGLE_GPU_ENV] = "1"
        if "CUDA_VISIBLE_DEVICES" not in os.environ:
            os.environ["CUDA_VISIBLE_DEVICES"] = _LAUNCHER["single_visible_dev"]
        main()
        return
    raise RuntimeError("four-card Stage2 must be launched by tools/stage2_runtime/launcher.py")


if __name__ == "__main__":
    _launch_via_torchrun()

