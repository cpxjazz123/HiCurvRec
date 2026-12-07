"""HiD-VAE Stage 1 (arXiv:2508.04618v2) on the frozen TIGER RQ-VAE recipe.

Loss (paper Eq. 8 plus the standard RQ-VAE codebook term):
    L = L_recon + L_codebook + 0.25 * L_commit
        + 1.0 * sum_l (L_align^(l) + L_pred^(l))
        + 2.0 * L_unique

``L_codebook`` = sum_l ||sg[r_{l-1}] - e^(l)||^2 is the frozen baseline's
quantization term; the paper's appendix spells out only the encoder commitment
(L_commit), but the RQ-VAE codewords must still be learned.  All other terms
follow the paper text exactly.

L_align is batched cosine InfoNCE with tau=0.07 on z_q^(l) against P_l(t^(l));
L_pred is a per-level focal classifier (gamma=2.0) on z_q^(l); L_unique is the
margin-0.9 cosine penalty on z0 for items whose full three-code ID collides in
the same batch.

The Amazon-2018 item table has no category column.  The L=3 hierarchy is built
deterministically from sentence_t5.npy by nested K-Means (32/128/512, seed 42)
and cached in the ARM's result directory; the tag embeddings are the class
centroids in the same 768-d sentence space.  This is the only adaptation of
the paper's LLM tag-generation stage and is recorded in the alignment evidence.

Frozen protocol constants follow CLAUDE.md and Issue #817: EPOCHS=1000, the
paper's Stage-1 BATCH_SIZE_PER_RANK=128 / LR=3e-4 / AdamW with one
``optimizer.step()`` per batch (Issue #817 removed the old epoch-level step),
seed 42, codebooks 3 x 256 x 32, BETA=0.25.  No early stopping and no
CLI/environment hyperparameter overrides.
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

import hierarchical_tags
import hidvae
from hidvae import HiDVAEStack


# === Paths (CLAUDE.md 19b0): derived from the repo marker, never absolute ===
ARM_NAME = "TIGER_2018_hidvae_rq"
ARM_VARIANT = "HiD-VAE"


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
TAG_CACHE_NAME = "hierarchical_tags.npz"


# === Frozen protocol hyperparameters (Issue #817 / CLAUDE.md) ===
# Issue #817: paper Stage 1 uses batch 128 / LR 3e-4 and one optimizer.step()
# per batch; the old per-rank 4096 / LR 1e-3 epoch-level update is gone.
EPOCHS              = 1000
SCHEDULE_EPOCHS     = 1000
BATCH_SIZE_PER_RANK = 128
LR                  = 3e-4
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
NUM_WORKERS         = 0
EVAL_INTERVAL       = 50

# === HiD-VAE losses (paper Sec. 3.4-3.7) ===
TAU          = hidvae.TAU
BETA_SUP     = hidvae.BETA_SUP
BETA_UNIQUE  = hidvae.BETA_UNIQUE
UNIQUE_MARGIN = hidvae.UNIQUE_MARGIN
FOCAL_GAMMA  = hidvae.FOCAL_GAMMA
TAG_LEVEL_SIZES = hidvae.TAG_LEVEL_SIZES
TAG_SUBCLUSTERS = hidvae.TAG_SUBCLUSTERS
TAG_SEED        = hidvae.TAG_SEED


# === DDP launcher (same contract as the frozen baseline) ===
SINGLE_GPU_ENV = "GENREC_SINGLE_GPU"

_LAUNCHER = {
    "torchrun":    str(Path(sys.executable).parent / "torchrun"),
    "script":      os.path.abspath(__file__),
    "nproc":       4,
    "master_port": 50202,
    "log":         str(LOG_DIR / "train_migrated.log"),
    "visible_dev": "0,1,2,3",
}


# === metrics JSONL (rank 0 only) ===
_metrics_lock = threading.Lock()
_T0 = time.time()
_metrics_truncated = False


def _record(rank: int, event: str, **fields: Any) -> None:
    if rank != 0:
        return
    rec = {"event": event, "timestamp": time.time(), "wall_time_s": round(time.time() - _T0, 3)}
    rec.update(fields)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    global _metrics_truncated
    with _metrics_lock:
        if not _metrics_truncated:
            open(METRICS_PATH, "w", encoding="utf-8").close()
            _metrics_truncated = True
        with open(METRICS_PATH, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            handle.flush()
            try:
                os.fsync(handle.fileno())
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
    suffix = Path(path).suffix.lower()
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
        raise ValueError("PCA dimension must be smaller than the input dimension")
    from sklearn.decomposition import PCA

    reduced = PCA(n_components=pca_dim, whiten=True, random_state=seed).fit_transform(embeddings)
    return reduced.astype("float32", copy=False)


def initialize_tiger_weights(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)


def _extend_collisions(tokens: np.ndarray, codebook_sizes: list[int]) -> np.ndarray:
    """RecBole3.0's fixed fourth SID column for items sharing the first three codes."""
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


def save_final_checkpoint_and_export(
    model: nn.Module,
    embeddings: torch.Tensor,
    checkpoint: Path,
    output_sid: Path,
    output_json: Path,
    codebook_sizes: list[int],
    final_collision: float,
    epoch: int,
    seed: int,
    tag_metadata: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Save the final-epoch weights and export the SID they produce."""
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    embeddings = embeddings.to(device)
    tokenizer = getattr(model, "tokenizer", model)
    tokenizer.eval()
    report = {
        "tag_hierarchy": tag_metadata or {},
        "seed": int(seed),
        "levels": [int(size) for size in codebook_sizes],
    }
    for layer in tokenizer.rq.vq_layers:
        layer._skip_ddp_reduce = True
    try:
        with torch.no_grad():
            raw_tokens = tokenizer.get_indices(embeddings, infer_use_sk=False).cpu().numpy().astype(np.int64)
    finally:
        for layer in tokenizer.rq.vq_layers:
            layer._skip_ddp_reduce = False
    report["raw_collision"] = hidvae.collision_rate(torch.from_numpy(raw_tokens))
    report["raw_unique"] = int(len(np.unique(raw_tokens, axis=0)))
    torch.save(
        {
            "state_dict": {name: value.detach().cpu().clone()
                           for name, value in model.state_dict().items()},
            "epoch": int(epoch),
            "collision": float(final_collision),
            "selection": "final_epoch",
            "mechanism": "hid_vae",
            "hidvae": report,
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
    return raw_tokens, sid, report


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


# Issue #817: the 1-epoch scale audit measures per-term gradients on the core
# tokenizer modules only; the supervision heads are auxiliary by construction.
LOSS_TERMS = ("recon", "commit", "codebook", "align", "pred", "unique")
CORE_MODULE_PREFIXES = ("tokenizer.encoder.", "tokenizer.rq.", "tokenizer.decoder.")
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
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    tag_centroids: list[torch.Tensor],
    epoch_items: int,
    grad_clip: float,
    audit: dict | None = None,
    audit_batches: int = SCALE_AUDIT_BATCHES,
) -> tuple[dict[str, float], list[float], list[int], int]:
    """One epoch with one ``optimizer.step()`` and scheduler step per batch.

    Returns the share-weighted loss totals, per-batch collisions, per-batch
    unused-code counts and the number of optimizer steps.  ``audit`` (used by
    the Issue #817 1-epoch smoke) collects per-term gradient norms on the
    encoder/rq/decoder and their share of the total gradient norm for the first
    ``audit_batches`` batches.
    """
    model.train()
    totals = {name: 0.0 for name in ("total", *LOSS_TERMS)}
    collisions: list[float] = []
    unused_codes: list[int] = []
    core_parameters = _core_parameters(model) if audit is not None else []
    if audit is not None:
        audit.setdefault("batches", [])
    audit_left = int(audit_batches) if audit is not None else 0
    steps = 0
    for batch, labels in loader:
        batch = batch.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        outputs = model(batch, labels, tag_centroids)
        if audit_left > 0:
            term_norms = {
                name: _gradient_norm(outputs[name], core_parameters)
                for name in LOSS_TERMS
            }
            total_norm = _gradient_norm(outputs["total"], core_parameters)
            audit["batches"].append({
                "step": steps,
                "losses": {name: float(outputs[name].detach())
                           for name in ("total", *LOSS_TERMS)},
                "grad_norm": term_norms,
                "grad_norm_total": total_norm,
                "grad_norm_share": {
                    name: (term_norms[name] / total_norm if total_norm > 0 else 0.0)
                    for name in LOSS_TERMS
                },
            })
            audit_left -= 1
        share = float(batch.shape[0]) / float(max(epoch_items, 1))
        optimizer.zero_grad(set_to_none=True)
        outputs["total"].backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()
        steps += 1
        for name in totals:
            totals[name] += float(outputs[name].detach()) * share
        collisions.append(float(outputs["collision"]))
        unused_codes.append(int(outputs["unused"]))
    return totals, collisions, unused_codes, steps


def main(scale_audit: dict | None = None) -> None:
    # === DDP initialization ===
    if os.environ.get(SINGLE_GPU_ENV) == "1":
        rank, world_size, local_rank = 0, 1, 0
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print("[single card] one process, one rank, paper batch 128", flush=True)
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

    # Deterministic L=3 tags from item content only; rank 0 builds the cache,
    # the other ranks load it after the barrier.
    tag_cache = RESULT_DIR / TAG_CACHE_NAME
    if world_size > 1:
        if rank == 0:
            tag_data = hierarchical_tags.load_or_build(
                tag_cache, EMBEDDING_FILE,
                level_sizes=TAG_LEVEL_SIZES, subclusters=TAG_SUBCLUSTERS, seed=TAG_SEED)
        dist.barrier()
        if rank != 0:
            tag_data = hierarchical_tags.load_cache(tag_cache)
    else:
        tag_data = hierarchical_tags.load_or_build(
            tag_cache, EMBEDDING_FILE,
            level_sizes=TAG_LEVEL_SIZES, subclusters=TAG_SUBCLUSTERS, seed=TAG_SEED)
    labels_all = np.asarray(tag_data["labels"], dtype=np.int64)
    tag_centroids = [torch.from_numpy(centroid).to(device) for centroid in tag_data["centroids"]]
    tag_metadata = dict(tag_data["metadata"])
    tag_metadata["cache"] = str(tag_cache)
    tag_metadata["cache_sha256"] = _sha256(tag_cache)

    all_embeddings = torch.from_numpy(embeddings)
    train_embeddings = all_embeddings[torch.from_numpy(train_ids)]
    train_labels = torch.from_numpy(labels_all[train_ids])

    config = _tokenizer_config()
    model = HiDVAEStack(
        config, in_dim=embeddings.shape[1], tag_dim=embeddings.shape[1],
        level_sizes=TAG_LEVEL_SIZES,
    ).to(device)
    if XAVIER_INIT:
        initialize_tiger_weights(model.tokenizer)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank,
                    find_unused_parameters=False)

    train_dataset = TensorDataset(train_embeddings, train_labels)
    train_sampler = DistributedSampler(
        train_dataset, num_replicas=world_size, rank=rank,
        shuffle=True, seed=SEED, drop_last=False) if world_size > 1 else None
    loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE_PER_RANK,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
        persistent_workers=False,
    )

    if OPTIMIZER.lower() == "adagrad":
        optimizer = torch.optim.Adagrad(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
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
        print(f"[RecBole RQ-VAE] device={device} all_items={len(all_embeddings)} "
              f"train_items={len(train_embeddings)} world_size={world_size}", flush=True)
        _record(
            rank, "train_start", epochs=EPOCHS, batch_size_per_rank=BATCH_SIZE_PER_RANK,
            total_batch_size=BATCH_SIZE_PER_RANK * world_size, lr=LR, weight_decay=WEIGHT_DECAY,
            steps_per_epoch=steps_per_epoch, total_steps=total_steps,
            schedule_epochs=SCHEDULE_EPOCHS, per_batch_optimizer_step=True,
            hidden_sizes=list(HIDDEN_SIZES), codebook_num=CODEBOOK_NUM,
            codebook_size=list(CODEBOOK_SIZE), codebook_dim=CODEBOOK_DIM, beta=BETA,
            vq_type=VQ_TYPE, ema_decay=EMA_DECAY, sk_epsilon=SK_EPSILON, sk_iters=SK_ITERS,
            pca_dim=PCA_DIM, xavier_init=XAVIER_INIT, warmup_epochs=WARMUP_EPOCHS,
            gradient_clip_norm=GRADIENT_CLIP_NORM, optimizer=OPTIMIZER, seed=SEED,
            num_workers=NUM_WORKERS, eval_interval=EVAL_INTERVAL, early_stop="disabled",
            all_items=len(all_embeddings), train_items=len(train_embeddings),
            embedding_shape=list(embeddings.shape), world_size=world_size,
            mechanism="hid_vae", tau=TAU, beta_sup=BETA_SUP, beta_unique=BETA_UNIQUE,
            unique_margin=UNIQUE_MARGIN, focal_gamma=FOCAL_GAMMA,
            tag_level_sizes=list(TAG_LEVEL_SIZES), tag_subclusters=TAG_SUBCLUSTERS,
            tag_seed=TAG_SEED, tag_hierarchy=tag_metadata,
        )

    # === codebook init: rank 0 only (KMeans on the training items, frozen protocol) ===
    if rank == 0:
        print("[RecBole RQ-VAE] initializing codebooks with KMeans", flush=True)
    raw_module = model.module if isinstance(model, DDP) else model
    with torch.no_grad():
        raw_module.tokenizer.init_codebook(train_embeddings.to(device))
    if world_size > 1:
        dist.barrier()

    final_collision = float("inf")
    final_raw_unique = 0
    codebook_sizes = list(config.codebook_size)

    for epoch in range(1, EPOCHS + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch - 1)
        epoch_t0 = time.time()
        epoch_items = len(train_sampler) if train_sampler is not None else len(loader.dataset)
        totals, collisions, unused_codes, epoch_steps = train_epoch(
            model, loader, optimizer, scheduler, device, tag_centroids,
            epoch_items, GRADIENT_CLIP_NORM,
            audit=scale_audit if epoch == 1 else None)
        if not all(np.isfinite(value) for value in totals.values()):
            raise RuntimeError(f"HiD-VAE loss became non-finite at epoch {epoch}")
        epoch_time_s = round(time.time() - epoch_t0, 3)

        local = torch.tensor([totals[name] for name in totals], device=device)
        if world_size > 1:
            dist.all_reduce(local, op=dist.ReduceOp.SUM)
            local = local / world_size
        averaged = {name: float(local[index].item()) for index, name in enumerate(totals)}
        cur_lr = optimizer.param_groups[0]["lr"]

        if epoch % EVAL_INTERVAL != 0 and epoch != EPOCHS:
            if rank == 0:
                print(f"[HiD-VAE] epoch={epoch} loss={averaged['total']:.8f} "
                      f"recon={averaged['recon']:.8f} align={averaged['align']:.6f} "
                      f"pred={averaged['pred']:.6f} unique={averaged['unique']:.6f} "
                      f"lr={cur_lr:.3e} time={epoch_time_s}s", flush=True)
                _record(rank, "train", epoch=epoch, loss=averaged["total"],
                        recon=averaged["recon"], commit=averaged["commit"], codebook=averaged["codebook"],
                        align=averaged["align"], pred=averaged["pred"],
                        unique=averaged["unique"], lr=cur_lr, epoch_time_s=epoch_time_s,
                        steps=epoch_steps,
                        cumulative_time_s=round(time.time() - _T0, 3),
                        unused_codes=int(np.mean(unused_codes)) if unused_codes else 0)
            continue

        model.eval()
        for layer in raw_module.tokenizer.rq.vq_layers:
            layer._skip_ddp_reduce = True
        try:
            if rank == 0:
                with torch.no_grad():
                    raw_tokens = raw_module.tokenizer.get_indices(
                        all_embeddings.to(device), infer_use_sk=False
                    ).cpu().numpy().astype(np.int64)
                raw_unique = int(len(np.unique(raw_tokens, axis=0)))
                collision_v = 1.0 - raw_unique / len(raw_tokens)
                final_collision = collision_v
                final_raw_unique = raw_unique
                dynamics = hidvae.codebook_diagnostics(
                    torch.from_numpy(raw_tokens),
                    [layer.embed.weight for layer in raw_module.tokenizer.rq.vq_layers],
                )
                print(f"[HiD-VAE] epoch={epoch} loss={averaged['total']:.8f} "
                      f"recon={averaged['recon']:.8f} align={averaged['align']:.6f} "
                      f"pred={averaged['pred']:.6f} unique={averaged['unique']:.6f} "
                      f"lr={cur_lr:.3e} raw_unique={raw_unique}/{len(raw_tokens)} "
                      f"collision={collision_v:.6f} "
                      f"used={[row['used_codes'] for row in dynamics['levels']]} "
                      f"K_eff={[round(row['K_eff'], 3) for row in dynamics['levels']]} "
                      f"time={epoch_time_s}s", flush=True)
                _record(rank, "train", epoch=epoch, loss=averaged["total"],
                        recon=averaged["recon"], commit=averaged["commit"], codebook=averaged["codebook"],
                        align=averaged["align"], pred=averaged["pred"],
                        unique=averaged["unique"], lr=cur_lr, epoch_time_s=epoch_time_s,
                        steps=epoch_steps,
                        cumulative_time_s=round(time.time() - _T0, 3),
                        unused_codes=int(np.mean(unused_codes)) if unused_codes else 0,
                        raw_unique=raw_unique, raw_total=len(raw_tokens), collision=collision_v,
                        dynamics=dynamics)
        finally:
            for layer in raw_module.tokenizer.rq.vq_layers:
                layer._skip_ddp_reduce = False
        if world_size > 1:
            dist.barrier()

    if rank == 0:
        raw_tokens, sid, report = save_final_checkpoint_and_export(
            raw_module, all_embeddings, CHECKPOINT, OUTPUT_SID, OUTPUT_JSON,
            codebook_sizes, final_collision, EPOCHS, SEED, tag_metadata=tag_metadata)
        _record(
            rank, "ckpt_saved", epoch=EPOCHS, path=str(CHECKPOINT),
            reason="final_epoch", collision=final_collision, raw_unique=final_raw_unique,
        )
        print(f"[RecBole RQ-VAE] exported raw_shape={raw_tokens.shape} "
              f"sid_shape={sid.shape} unique={len(np.unique(sid, axis=0))} -> {OUTPUT_SID}",
              flush=True)
        _record(
            rank, "train_end", total_wall_time_s=round(time.time() - _T0, 3),
            final_collision=final_collision, checkpoint_selection="final_epoch",
            sid_shape=list(sid.shape), output_sid=str(OUTPUT_SID),
            output_json=str(OUTPUT_JSON), unique_after_extend=len(np.unique(sid, axis=0)),
            hidvae_diagnostics=report,
        )

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _launch_via_torchrun() -> None:
    """Four-rank launch, same contract as the frozen baseline (port 50202)."""
    if int(os.environ.get("RANK", -1)) >= 0:
        return
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = _LAUNCHER["visible_dev"]
    env["NCCL_IB_DISABLE"] = "1"
    env["NCCL_P2P_DISABLE"] = "1"
    env["NCCL_SHM_DISABLE"] = "1"
    env["NCCL_TIMEOUT"] = "3600"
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
