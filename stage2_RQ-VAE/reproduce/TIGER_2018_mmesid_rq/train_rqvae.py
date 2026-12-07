"""TIGER RQ-VAE + MME-SID (MM-RQ-VAE, arXiv:2509.02017v1), issue #798.

The frozen TIGER recipe (AdamW, codebook sizes, KMeans init, seed 42, 1000
epochs, final-epoch checkpoint) is kept, with Issue #819 aligning the
paper-coupled optimisation to the official MM-RQ-VAE launch script
(``train_tokenizer_MM.sh``): batch 1024, LR 2e-4, AdamW weight decay 1e-4,
``--recon 3``, ``align=0.01``, and one ``optimizer.step()`` per batch instead
of the old epoch-level accumulated update.
The added mechanism is the paper's MM-RQ-VAE objective on the two modalities
available in this project:

  * the semantic branch on ``sentence_t5.npy``;
  * an auxiliary branch on the frozen 64-d collaborative feature
    ``results/research/issue354/collab_354.npz`` (the paper's image branch is
    absent, so this is the documented minimal two-modality adaptation);
  * MK-MMD reconstruction (one Gaussian kernel, alpha=0.5) for both branches;
  * standard RQ-VAE quantisation for both branches;
  * InfoNCE between the two cumulative quantised vectors (align=0.01,
    temperature=0.1, in-batch diagonal positives).

Only the semantic branch exports SIDs.  The 1-epoch smoke is an internal
verification entry; no formal Stage2/Stage3 training is performed by this task.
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

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset, DistributedSampler

from model import RQVAE
from train_config import load_train_config
import mme_sid


# === Paths (CLAUDE.md 19b0): derived from the repo marker, never absolute ===
ARM_NAME = "TIGER_2018_mmesid_rq"
ARM_VARIANT = "MME-SID"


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


# === Frozen Stage2 config: only this JSON is authoritative ===
CONFIG = load_train_config(Path(__file__).resolve().with_name("config") / "train_config.json")
EPOCHS              = CONFIG.EPOCHS
SCHEDULE_EPOCHS     = CONFIG.SCHEDULE_EPOCHS
BATCH_SIZE_PER_RANK = CONFIG.BATCH_SIZE_PER_RANK
LR                  = CONFIG.LR
WEIGHT_DECAY        = CONFIG.WEIGHT_DECAY
HIDDEN_SIZES        = tuple(CONFIG.HIDDEN_SIZES)
CODEBOOK_NUM        = CONFIG.CODEBOOK_NUM
CODEBOOK_SIZE       = tuple(CONFIG.CODEBOOK_SIZE)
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
# 保留 final-epoch checkpoint 仅作为导出用的最后一次快照.


# === DDP launcher 配置 (与 stage3 不同 master_port 避免冲突) ===
# Issue #819: the official MM-RQ-VAE launch runs one process on one card with
# batch 1024.  The framework's torchrun path is kept for a future multi-card
# dispatch; this host shows one card, so the single-card branch below runs the
# official batch in one process (the launcher is not used by the sentinel).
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


# Issue #819: the scale audit measures per-term gradients on the two branches'
# encoders, quantisers and decoders; the InfoNCE/MMD composition is the
# official compute_loss decomposition.
AUDIT_TERMS = ("recon", "main_mmd", "collab_mmd", "quant", "align")
CORE_MODULE_PREFIXES = (
    "encoder.", "rq.", "decoder.",
    "collab_encoder.", "collab_rq.", "collab_decoder.",
)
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
    criterion,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    epoch_items: int,
    grad_clip: float,
    audit: dict | None = None,
    audit_batches: int = SCALE_AUDIT_BATCHES,
) -> tuple[dict[str, float], int]:
    """One epoch with one ``optimizer.step()`` and scheduler step per batch.

    ``audit`` (used by the Issue #819 1-epoch smoke) collects per-term gradient
    norms on both branches' encoder/rq/decoder for the first ``audit_batches``
    batches.  Returns the sample-weighted loss totals and the step count.
    """
    model.train()
    totals = {name: 0.0 for name in ("total", *AUDIT_TERMS)}
    core_parameters = _core_parameters(model) if audit is not None else []
    if audit is not None:
        audit.setdefault("batches", [])
    audit_left = int(audit_batches) if audit is not None else 0
    steps = 0
    for batch, collab in loader:
        batch = batch.to(device, non_blocking=True)
        collab = collab.to(device, non_blocking=True)
        outputs = model(batch, collab, return_latent=True)
        (
            reconstructed,
            quant_loss,
            _unused_codes,
            _tokens,
            collab_reconstructed,
            collab_quant_loss,
            _collab_unused,
            _encoded,
            _collab_encoded,
            quantized,
            collab_quantized,
        ) = outputs
        loss, stats, terms = criterion(
            reconstructed,
            collab_reconstructed,
            batch,
            collab,
            quant_loss,
            collab_quant_loss,
            quantized,
            collab_quantized,
        )
        if not torch.isfinite(loss):
            raise RuntimeError("MME-SID loss became non-finite")
        if audit_left > 0:
            term_norms = {
                name: _gradient_norm(terms[name], core_parameters)
                for name in AUDIT_TERMS
            }
            total_norm = _gradient_norm(terms["total"], core_parameters)
            audit["batches"].append({
                "step": steps,
                "losses": {name: float(stats[name]) for name in ("total", *AUDIT_TERMS)},
                "grad_norm": term_norms,
                "grad_norm_total": total_norm,
                "grad_norm_share": {
                    name: (term_norms[name] / total_norm if total_norm > 0 else 0.0)
                    for name in AUDIT_TERMS
                },
            })
            audit_left -= 1
        share = float(batch.shape[0]) / float(max(epoch_items, 1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()
        steps += 1
        for name in totals:
            totals[name] += float(stats[name]) * share
    return totals, steps


def main(scale_audit: dict | None = None) -> None:
    # === DDP 初始化 ===
    if os.environ.get(SINGLE_GPU_ENV) == "1":
        rank, world_size, local_rank = 0, 1, 0
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print("[single card] one process, one rank, official batch 1024", flush=True)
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
    collab_all = mme_sid.load_collab(REPO_ROOT / mme_sid.COLLAB_PATH)
    if len(collab_all) != len(all_embeddings):
        raise ValueError(
            "collaborative feature rows do not match item rows: %d != %d"
            % (len(collab_all), len(all_embeddings))
        )
    train_collab = collab_all[torch.from_numpy(train_ids)]
    config = _tokenizer_config()
    model = RQVAE(config, in_dim=embeddings.shape[1], collab_dim=collab_all.shape[1]).to(device)
    if XAVIER_INIT:
        initialize_tiger_weights(model)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    # The two modalities stay row-aligned.  InfoNCE uses the in-batch diagonal,
    # exactly as the paper's rqvae_mm.py; no item-id teacher lookup is needed.
    train_dataset = TensorDataset(train_embeddings, train_collab)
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
    mme_loss = mme_sid.MMELoss().to(device)

    if OPTIMIZER.lower() == "adagrad":
        optimizer = torch.optim.Adagrad(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    # Issue #819: one optimizer step per batch (official MM-RQ-VAE trainer),
    # so warmup/decay are expressed in optimisation steps.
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
        _record(rank, "mechanism", **mme_sid.MMELoss.identity())
        _record(rank, "train_start", epochs=EPOCHS, batch_size_per_rank=BATCH_SIZE_PER_RANK, total_batch_size=BATCH_SIZE_PER_RANK*world_size, lr=LR, weight_decay=WEIGHT_DECAY, steps_per_epoch=steps_per_epoch, total_steps=total_steps, schedule_epochs=SCHEDULE_EPOCHS, per_batch_optimizer_step=True, hidden_sizes=list(HIDDEN_SIZES), codebook_num=CODEBOOK_NUM, codebook_size=list(CODEBOOK_SIZE), codebook_dim=CODEBOOK_DIM, beta=BETA, vq_type=VQ_TYPE, ema_decay=EMA_DECAY, sk_epsilon=SK_EPSILON, sk_iters=SK_ITERS, pca_dim=PCA_DIM, xavier_init=XAVIER_INIT, warmup_epochs=WARMUP_EPOCHS, gradient_clip_norm=GRADIENT_CLIP_NORM, optimizer=OPTIMIZER, seed=SEED, num_workers=NUM_WORKERS, eval_interval=EVAL_INTERVAL, early_stop="disabled", all_items=len(all_embeddings), train_items=len(train_embeddings), embedding_shape=list(embeddings.shape), world_size=world_size, mechanism="mme_sid", config_sha256=CONFIG.sha256, config_path=CONFIG.path, source="arXiv:2509.02017v1")

    # === codebook init: only rank 0 (codebook 不是 DDP 参数, 全 rank 共享) ===
    if rank == 0:
        print("[RecBole RQ-VAE] initializing codebooks with KMeans", flush=True)
    raw_module = model.module if isinstance(model, DDP) else model
    with torch.no_grad():
        raw_module.init_codebook(
            train_embeddings.to(device), train_collab.to(device), device
        )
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
        epoch_items = len(train_sampler) if train_sampler is not None else len(loader.dataset)
        totals, epoch_steps = train_epoch(
            model, loader, mme_loss, optimizer, scheduler, device,
            epoch_items, GRADIENT_CLIP_NORM,
            audit=scale_audit if epoch == 1 else None)
        epoch_time_s = round(time.time() - _epoch_t0, 3)

        loss_keys = ("total", *AUDIT_TERMS)
        local_totals = torch.tensor([totals[name] for name in loss_keys], device=device)
        if world_size > 1:
            dist.all_reduce(local_totals, op=dist.ReduceOp.SUM)
            local_totals = local_totals / world_size
        averaged = {name: float(local_totals[index].item())
                    for index, name in enumerate(loss_keys)}
        avg_loss = averaged["total"]
        avg_recon = averaged["recon"]
        avg_terms = averaged
        cur_lr = optimizer.param_groups[0]["lr"]

        # === 非 eval 间隔: 只 log train 行 ===
        if epoch % EVAL_INTERVAL != 0 and epoch != EPOCHS:
            if rank == 0:
                print(
                    f"[RQ-VAE] epoch={epoch} loss={avg_loss:.8f} recon={avg_recon:.8f} "
                    f"mmd_main={avg_terms['main_mmd']:.6f} mmd_collab={avg_terms['collab_mmd']:.6f} "
                    f"quant={avg_terms['quant']:.6f} align={avg_terms['align']:.6f} "
                    f"lr={cur_lr:.3e} time={epoch_time_s}s",
                    flush=True,
                )
                _record(
                    rank, "train", epoch=epoch, loss=avg_loss, recon=avg_recon,
                    mme_mmd_main=avg_terms["main_mmd"],
                    mme_mmd_collab=avg_terms["collab_mmd"],
                    mme_quant=avg_terms["quant"], mme_align=avg_terms["align"],
                    lr=cur_lr, epoch_time_s=epoch_time_s, steps=epoch_steps,
                    cumulative_time_s=round(time.time() - _T0, 3),
                )
            continue

        # === eval 间隔: only rank 0 跑 (避免 4 卡 N× 全集评估) ===
        model.eval()
        # Skip DDP all_reduce inside VQLayer.forward when rank 0 runs eval alone:
        # rank 1-3 are stuck in barrier and won't join, would deadlock.
        for layer in raw_module.rq.vq_layers:
            layer._skip_ddp_reduce = True
        for layer in raw_module.collab_rq.vq_layers:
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
                dynamics = mme_sid.codebook_diagnostics(
                    torch.from_numpy(raw_tokens),
                    [layer.get_code_embs() for layer in raw_module.rq.vq_layers],
                )
                with torch.no_grad():
                    collab_tokens = raw_module.collab_rq(
                        raw_module.collab_encoder(collab_all.to(device)),
                        infer_use_sk=False,
                    )[3].cpu().numpy().astype(np.int64)
                collab_dynamics = mme_sid.codebook_diagnostics(
                    torch.from_numpy(collab_tokens),
                    [layer.get_code_embs() for layer in raw_module.collab_rq.vq_layers],
                )
                print(
                    f"[RQ-VAE] epoch={epoch} loss={avg_loss:.8f} recon={avg_recon:.8f} "
                    f"lr={cur_lr:.3e} raw_unique={raw_unique}/{len(raw_tokens)} "
                    f"collision={collision_v:.6f} "
                    f"used={[row['used_codes'] for row in dynamics['levels']]} "
                    f"K_eff={[round(row['K_eff'], 3) for row in dynamics['levels']]} "
                    f"time={epoch_time_s}s",
                    flush=True,
                )
                _record(
                    rank, "train", epoch=epoch, loss=avg_loss, recon=avg_recon,
                    mme_mmd_main=avg_terms["main_mmd"],
                    mme_mmd_collab=avg_terms["collab_mmd"],
                    mme_quant=avg_terms["quant"], mme_align=avg_terms["align"],
                    lr=cur_lr, epoch_time_s=epoch_time_s, steps=epoch_steps,
                    cumulative_time_s=round(time.time() - _T0, 3),
                    raw_unique=raw_unique, raw_total=len(raw_tokens), collision=collision_v,
                    dynamics=dynamics, collab_dynamics=collab_dynamics,
                )
        finally:
            for layer in raw_module.rq.vq_layers:
                layer._skip_ddp_reduce = False
            for layer in raw_module.collab_rq.vq_layers:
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
                raw_tokens = raw_module.get_indices(
                    all_embeddings.to(device), infer_use_sk=False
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
