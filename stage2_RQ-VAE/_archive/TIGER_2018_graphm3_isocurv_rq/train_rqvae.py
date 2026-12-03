"""TIGER + issue #488 triangle-motif spectral coordinates.

This arm replaces the frozen behaviour-contrastive term and the #376 diffusion
co-allocation term with one fixed item-level target.  A linear readout reads the
public cumulative hard-quantized vector (the existing STE backward path) and
regresses a frozen 32-dimensional spectral coordinate of the **triangle-motif
graph** `(A^2 . A)` of the 2018 training item graph; the plain diffusion
coordinate of issue #378 is removed entirely.  There are no negative pairs and
no learned co-assignment term.

Everything the frozen baseline fixes stays fixed: 1000 epochs, the deduplicated
item batch, AdamW warmup + linear decay, three 256-code books of dimension 32,
seed 42, KMeans `random_state=42`, public L1/L2 argmin and last-level Sinkhorn,
and the SID export.  The readout is training-only and is not saved in the
checkpoint or read by the exporter.

2026-12-01 (issue #378):
- the formal layout is the frozen four-rank recipe (global batch = 4 x 4096); a
  one-card host falls back to the single-card branch only when the probe/launcher
  selects it
- the delayed ramp is the same fraction of the 1000-epoch budget (epoch 500 to
  1000), but the cap is 0.02
- coverage, per-level codebook usage and maximum bucket are recorded at every
  evaluation and at export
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

from model import RQVAE
from graphcoord import GraphTarget, build_readout
import graphm3 as GM3


# === Paths (CLAUDE.md 19b0): derived from the repo marker, never absolute ===
ARM_NAME = "TIGER_2018_graphm3_isocurv_rq"
if ARM_NAME != "TIGER_2018_graphm3_isocurv_rq":
    raise RuntimeError(
        f"only the 'TIGER_2018_graphm3_isocurv_rq' mechanism may run in this tree; got {ARM_NAME!r}"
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
MOTIF_TARGET = REPO_ROOT.joinpath(*GM3.TARGET_REL)
METRICS_PATH = LOG_DIR / "training_metrics.jsonl"


# === 硬编码超参 (原 argparse default 值, 保留原 TIGER 默认) ===
EPOCHS              = 1000   # owner instruction 2026-11-29: 2018 dataset runs the shortened budget
BATCH_SIZE_PER_RANK = 1024       # issue #380: 1024 x 4 ranks = the frozen global 4096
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
# === Mechanism: fixed triangle-motif spectral coordinate readout (issue #488) ===
GRAPH_WEIGHT_MAX        = 0.02
GRAPH_HUBER_DELTA       = 1.0
GRAPH_COORD_DIM         = 32
GRAPH_SEED              = 42
RAMP_START_EPOCH        = 500    # same fraction of the 1000-epoch budget as the historical ramp
CHART_LR_FACTOR         = 5.0
CAL_INTERVAL            = 25
# CLAUDE.md §2: Stage2 不设任何 early-stop — 固定跑满 EPOCHS,
# 候选是否采用完全交由下游 stage3 test_R@10 裁决.
# 保留最后一次快照仅作为导出用.


# === Single-card launch contract (issue #378 freezes this layout) ===
SINGLE_GPU_ENV = "GENREC_SINGLE_GPU"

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


def sync_and_clip_external_grads(model, head, world_size: int, clip_norm: float) -> list:
    """All-reduce the out-of-DDP readout head and clip the joint norm."""
    external = list(head.parameters())
    if world_size > 1:
        for parameter in external:
            if parameter.grad is not None:
                dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
                parameter.grad /= world_size
    if clip_norm > 0:
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + external, clip_norm)
    return external


def chart_graph_loss(head, charted, target, valid, *, weight: float,
                     delta: float) -> torch.Tensor:
    """Huber readout on the chart-space latent against the charted target."""
    if float(weight) == 0.0:
        return charted.sum() * 0.0
    valid = valid.to(torch.bool)
    if not bool(valid.any()):
        return charted.sum() * 0.0
    return float(weight) * F.huber_loss(head(charted[valid]), target[valid],
                                        delta=float(delta))


from contextlib import contextmanager


@contextmanager
def _rank0_rq_inference(module):
    """Disable the per-layer DDP codebook reduction on a rank-0-only forward."""
    for layer in module.rq.vq_layers:
        layer._skip_ddp_reduce = True
    try:
        yield
    finally:
        for layer in module.rq.vq_layers:
            layer._skip_ddp_reduce = False


def calibrate_chart(module, embeddings, target_coords, target_valid) -> tuple[dict, dict]:
    """Freeze both chart scales in deterministic eval mode, then restore training."""
    was_training = module.training
    module.eval()
    try:
        with torch.no_grad():
            reference = module.encoder(embeddings)
            info_h = module.chart.calibrate_latent(reference)
            info_y = module.chart.calibrate_target(target_coords, target_valid)
    finally:
        module.train(was_training)
    return info_h, info_y


def recalibrate_chart_latent(module, embeddings) -> dict:
    """Periodic drift-free latent scale refresh (target scale stays frozen)."""
    was_training = module.training
    module.eval()
    try:
        with torch.no_grad():
            reference = module.encoder(embeddings)
            return module.chart.calibrate_latent(reference)
    finally:
        module.train(was_training)


def graph_weight(epoch: int) -> float:
    """Issue #488 ramp: 0 before epoch 500, linear to 0.02 at epoch 1000."""
    span = max(EPOCHS - RAMP_START_EPOCH, 1)
    alpha = min(max((epoch - RAMP_START_EPOCH) / span, 0.0), 1.0)
    return GRAPH_WEIGHT_MAX * alpha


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
    model = RQVAE(config, in_dim=embeddings.shape[1]).to(device)
    if XAVIER_INIT:
        initialize_tiger_weights(model)

    if _sha256_file(MOTIF_TARGET) != GM3.TARGET_SHA256:
        raise ValueError("triangle-motif coordinate target sha256 mismatch for issue #488")
    target = GraphTarget(MOTIF_TARGET)
    if target.seed != GRAPH_SEED or target.rank != GRAPH_COORD_DIM:
        raise ValueError("graph-coordinate target seed/rank disagrees with the frozen contract")
    target_coords, target_valid = target.tensors(device)
    head = build_readout(CODEBOOK_DIM, GRAPH_COORD_DIM).to(device)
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
        # The chart's alpha sits inside the module but is unused during the
        # cold epochs 1-500, so DDP must tolerate unused parameters.
        model = DDP(model, device_ids=[local_rank], output_device=local_rank,
                    find_unused_parameters=True)
    raw_module = model.module if isinstance(model, DDP) else model

    chart_alpha = raw_module.chart.alpha
    trunk = [value for name, value in model.named_parameters() if not name.endswith("chart.alpha")]
    groups = [
        {"params": trunk + list(head.parameters()), "lr": LR, "weight_decay": WEIGHT_DECAY},
        {"params": [chart_alpha], "lr": LR * CHART_LR_FACTOR, "weight_decay": 0.0},
    ]
    if OPTIMIZER.lower() == "adagrad":
        optimizer = torch.optim.Adagrad(groups)
    else:
        optimizer = torch.optim.AdamW(groups)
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
    print(
        f"[RecBole RQ-VAE] config: epochs={EPOCHS} batch_size_per_rank={BATCH_SIZE_PER_RANK} "
        f"accumulation_steps=1 global_batch={BATCH_SIZE_PER_RANK*world_size} lr={LR}",
        flush=True,
    )
    _record(
        rank, "train_start", epochs=EPOCHS, batch_size_per_rank=BATCH_SIZE_PER_RANK,
        local_batch_size=BATCH_SIZE_PER_RANK, gradient_accumulation_steps=1,
        total_batch_size=BATCH_SIZE_PER_RANK * world_size,
        global_batch_size=BATCH_SIZE_PER_RANK * world_size, lr=LR, weight_decay=WEIGHT_DECAY,
        hidden_sizes=list(HIDDEN_SIZES), codebook_num=CODEBOOK_NUM,
        codebook_size=list(CODEBOOK_SIZE), codebook_dim=CODEBOOK_DIM, beta=BETA,
        vq_type=VQ_TYPE, ema_decay=EMA_DECAY, sk_epsilon=SK_EPSILON, sk_iters=SK_ITERS,
        pca_dim=PCA_DIM, xavier_init=XAVIER_INIT, warmup_epochs=WARMUP_EPOCHS,
        gradient_clip_norm=GRADIENT_CLIP_NORM, optimizer=OPTIMIZER, seed=SEED,
        num_workers=NUM_WORKERS, eval_interval=EVAL_INTERVAL, early_stop="disabled",
        all_items=len(all_embeddings), train_items=len(train_embeddings),
        embedding_shape=list(embeddings.shape), world_size=world_size, single_card=single,
        mechanism="isocurv_prefix_curved_leaf_euclidean",
        graph_weight_max=GRAPH_WEIGHT_MAX, graph_huber_delta=GRAPH_HUBER_DELTA,
        graph_ramp_start_epoch=RAMP_START_EPOCH, graph_coord_dim=GRAPH_COORD_DIM,
        graph_seed=GRAPH_SEED, target_path=str(target.path), target_digest=target.digest,
        target_coverage=target.coverage,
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
        graph_losses: list[float] = []
        graph_valid_rows: list[int] = []
        epoch_weight = graph_weight(epoch)
        last_c = None
        last_gamma = None
        _epoch_t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        for batch, ids in loader:
            batch = batch.to(device, non_blocking=True)
            ids = ids.to(device, non_blocking=True)
            if epoch_weight > 0.0:
                (reconstructed, quant_loss, _, _, charted, restored,
                 encoded, curvature, gamma) = model(batch, return_quantized=True,
                                                    return_chart=True)
            else:
                reconstructed, quant_loss, _, _ = model(batch)
            loss, recon_loss = raw_module.compute_loss(batch, reconstructed, quant_loss)
            total = loss
            if epoch_weight > 0.0:
                charted_target = raw_module.chart.forward_target(target_coords[ids])
                aux = chart_graph_loss(head, charted, charted_target, target_valid[ids],
                                       weight=epoch_weight, delta=GRAPH_HUBER_DELTA)
                total = loss + aux
                last_c = curvature.detach()
                last_gamma = gamma.detach()
                graph_losses.append(float(aux.detach()))
                graph_valid_rows.append(int(target_valid[ids].sum().item()))
            if not torch.isfinite(total):
                raise RuntimeError(f"RQ-VAE loss became non-finite at epoch {epoch}")
            total.backward()
            sync_and_clip_external_grads(model, head, world_size, GRADIENT_CLIP_NORM)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(float(loss.detach()))
            recons.append(float(recon_loss.detach()))
        scheduler.step()
        if epoch == RAMP_START_EPOCH:
            # Issue #524: freeze the encoder/target reference radii and grids at
            # the end of epoch 500, then enable the chart for epochs 501-1000.
            if world_size > 1:
                dist.barrier()
            if rank == 0:
                info_h, info_y = calibrate_chart(raw_module, train_embeddings.to(device),
                                                 target_coords, target_valid)
                _record(rank, "chart_calibrated", epoch=epoch, **info_h, **info_y)
            raw_module.chart.calibrated.fill_(True)
            if world_size > 1:
                for buffer in raw_module.chart.calibration_buffers().values():
                    dist.broadcast(buffer, 0)
            raw_module.chart.calibrated.fill_(True)
            raw_module.chart.enabled = True
            _record(rank, "chart_enabled", epoch=epoch,
                    radius_h=raw_module.chart.radius_h.tolist(),
                    radius_y=raw_module.chart.radius_y.tolist())
            if world_size > 1:
                dist.barrier()
        if (RAMP_START_EPOCH < epoch < EPOCHS
                and (epoch - RAMP_START_EPOCH) % CAL_INTERVAL == 0):
            # Issue #527: refresh only the latent scale every 25 epochs so the
            # drifting encoder cannot inflate the charted energy; the last 25
            # epochs stay static for a stable endpoint.
            if world_size > 1:
                dist.barrier()
            if rank == 0:
                info = recalibrate_chart_latent(raw_module,
                                                train_embeddings.to(device))
                _record(rank, "chart_recalibrated", epoch=epoch, **info)
            if world_size > 1:
                for buffer in raw_module.chart.latent_buffers().values():
                    dist.broadcast(buffer, 0)
            if world_size > 1:
                dist.barrier()
        epoch_time_s = round(time.time() - _epoch_t0, 3)

        avg_loss = float(np.mean(losses)) if losses else 0.0
        avg_recon = float(np.mean(recons)) if recons else 0.0
        avg_graph = float(np.mean(graph_losses)) if graph_losses else 0.0
        avg_graph_valid = float(np.mean(graph_valid_rows)) if graph_valid_rows else 0.0
        if world_size > 1:
            stats = torch.tensor([avg_loss, avg_recon, avg_graph, avg_graph_valid],
                                 dtype=torch.float64, device=device)
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            stats /= world_size
            avg_loss, avg_recon, avg_graph, avg_graph_valid = [float(value) for value in stats.tolist()]
        cur_lr = optimizer.param_groups[0]["lr"]
        curvature_trace = {}
        if rank == 0 and last_c is not None:
            curvature_trace = {
                "chart_enabled": bool(raw_module.chart.enabled),
                "curvatures": [float(value) for value in last_c],
                "gamma": [float(value) for value in last_gamma],
            }

        if epoch % EVAL_INTERVAL != 0 and epoch != EPOCHS:
            print(
                f"[RQ-VAE] epoch={epoch} loss={avg_loss:.8f} recon={avg_recon:.8f} "
                f"graph={avg_graph:.6f} w={epoch_weight:.4f} valid={avg_graph_valid:.0f} "
                f"lr={cur_lr:.3e} time={epoch_time_s}s",
                flush=True,
            )
            _record(
                rank, "train", epoch=epoch, loss=avg_loss, recon=avg_recon,
                graph_loss=avg_graph, graph_weight=epoch_weight,
                graph_valid_rows=avg_graph_valid, graph_coverage=target.coverage,
                lr=cur_lr, epoch_time_s=epoch_time_s,
                cumulative_time_s=round(time.time() - _T0, 3),
                **curvature_trace,
            )
            continue

        model.eval()
        if rank == 0:
            with _rank0_rq_inference(raw_module):
                with torch.no_grad():
                    raw_tokens = raw_module.get_indices(
                        all_embeddings.to(device), infer_use_sk=False
                    ).cpu().numpy().astype(np.int64)
            raw_unique = int(len(np.unique(raw_tokens, axis=0)))
            collision_v = 1.0 - raw_unique / len(raw_tokens)
            final_collision = collision_v
            final_raw_unique = raw_unique
            final_occupancy = level_occupancy(raw_tokens)
            print(
                f"[RQ-VAE] epoch={epoch} loss={avg_loss:.8f} recon={avg_recon:.8f} "
                f"graph={avg_graph:.6f} w={epoch_weight:.4f} lr={cur_lr:.3e} "
                f"raw_unique={raw_unique}/{len(raw_tokens)} collision={collision_v:.6f} "
                f"coverage={target.coverage:.6f} occupancy={final_occupancy} time={epoch_time_s}s",
                flush=True,
            )
            _record(
                rank, "train", epoch=epoch, loss=avg_loss, recon=avg_recon,
                graph_loss=avg_graph, graph_weight=epoch_weight,
                graph_valid_rows=avg_graph_valid, graph_coverage=target.coverage,
                lr=cur_lr, epoch_time_s=epoch_time_s,
                cumulative_time_s=round(time.time() - _T0, 3),
                raw_unique=raw_unique, raw_total=len(raw_tokens), collision=collision_v,
                **curvature_trace, **final_occupancy,
            )
        if world_size > 1:
            dist.barrier()

    # Issue #524: every rank must end with the same chart and readout.
    chart_max_rank_diff = 0.0
    head_max_rank_diff = 0.0
    if world_size > 1:
        for label, values in (("chart", list(raw_module.chart.parameters())),
                              ("head", list(head.parameters()))):
            flat = torch.cat([value.detach().reshape(-1) for value in values])
            gathered = [torch.zeros_like(flat) for _ in range(world_size)]
            dist.all_gather(gathered, flat)
            stacked = torch.stack(gathered)
            diff = float((stacked.max(dim=0).values - stacked.min(dim=0).values).abs().max())
            if label == "chart":
                chart_max_rank_diff = diff
            else:
                head_max_rank_diff = diff
    _record(rank, "chart_sync", epoch=EPOCHS, world_size=world_size,
            chart_max_rank_diff=chart_max_rank_diff,
            head_max_rank_diff=head_max_rank_diff)
    if rank == 0:
        print(f"[RQ-VAE] chart max rank diff={chart_max_rank_diff:.12f} "
              f"head max rank diff={head_max_rank_diff:.12f}", flush=True)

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
        with _rank0_rq_inference(raw_module):
            with torch.no_grad():
                (_, _, _, _, audit_charted, audit_restored, audit_encoded,
                 audit_c, audit_gamma) = raw_module(
                    all_embeddings[audit_ids.cpu()].to(device), return_quantized=True,
                    return_chart=True)
                audit_target = raw_module.chart.forward_target(target_coords[audit_ids])
                audit_loss = chart_graph_loss(
                    head, audit_charted, audit_target, target_valid[audit_ids],
                    weight=1.0, delta=GRAPH_HUBER_DELTA)
                swapped = target_coords[audit_ids].clone()
                valid_rows = torch.where(target_valid[audit_ids])[0]
                if int(valid_rows.numel()) > 0:
                    swapped[int(valid_rows[0])] = swapped[int(valid_rows[0])] + 1.0
                audit_swap = chart_graph_loss(
                    head, audit_charted,
                    raw_module.chart.forward_target(swapped), target_valid[audit_ids],
                    weight=1.0, delta=GRAPH_HUBER_DELTA)
                energy_actual_h = float(
                    (raw_module.chart.forward_latent(audit_encoded) ** 2).mean()
                    / (audit_encoded ** 2).mean())
                target_audit = target_coords[audit_ids]
                valid_audit = target_valid[audit_ids]
                energy_actual_y = float(
                    (raw_module.chart.forward_target(target_audit[valid_audit]) ** 2).mean()
                    / (target_audit[valid_audit] ** 2).mean())
                radius_before = []
                radius_after = []
                for part in range(4):
                    block = audit_encoded[:, part * 8:(part + 1) * 8]
                    restored = audit_restored[:, part * 8:(part + 1) * 8]
                    radius_before.append(float(torch.linalg.vector_norm(block, dim=-1).mean()))
                    radius_after.append(float(torch.linalg.vector_norm(restored, dim=-1).mean()))
                curvature_stats = {
                    "curvatures": [float(value) for value in audit_c],
                    "gamma": [float(value) for value in audit_gamma],
                    "radius_before": radius_before,
                    "radius_after": radius_after,
                    "energy_ratio_h": [float(value) for value in
                                       raw_module.chart.gamma_latent(audit_c)],
                    "energy_ratio_y": [float(value) for value in
                                       raw_module.chart.gamma_target(audit_c)],
                    "chart_max_rank_diff": chart_max_rank_diff,
                    "head_max_rank_diff": head_max_rank_diff,
                    "actual_energy_ratio_h": energy_actual_h,
                    "actual_energy_ratio_y": energy_actual_y,
                }
        head_path = result_dir / "graphcoord_head.pth"
        head_meta_path = result_dir / "graphcoord_head.json"
        torch.save(
            {
                "state_dict": {name: value.detach().cpu().clone()
                               for name, value in head.state_dict().items()},
                "input_dim": CODEBOOK_DIM,
                "output_dim": GRAPH_COORD_DIM,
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
            "schema": "genrec.issue527.motif_coordinate_head/1",
            "head": str(head_path),
            "head_sha256": _sha256_file(head_path),
            "input_dim": CODEBOOK_DIM,
            "output_dim": GRAPH_COORD_DIM,
            "epoch": EPOCHS,
            "run_id": globals().get("RUN_ID"),
            "target_path": str(target.path),
            "target_sha256": _sha256_file(target.path),
            "target_digest": target.digest,
            "target_coverage": target.coverage,
            "rqvae_checkpoint": str(CHECKPOINT),
            "rqvae_checkpoint_sha256": _sha256_file(CHECKPOINT),
            "rqvae_state_dict_sha256": _state_dict_sha256(final_state),
            "audit_rows": int(audit_ids.numel()),
            "audit_loss": float(audit_loss.detach()),
            "audit_swap_delta": float((audit_swap - audit_loss).detach()),
            "curvature_stats": curvature_stats,
            "chart_radius_h": raw_module.chart.radius_h.tolist(),
            "chart_radius_y": raw_module.chart.radius_y.tolist(),
            "schema_chart": "genrec.issue527.isocurv/1",
        }
        head_meta["schema"] = "genrec.issue524.motif_coordinate_head/1"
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
        collision_export = 1.0 - len(np.unique(raw_tokens, axis=0)) / len(raw_tokens)
        if abs(collision_export - final_collision) > 0.0:
            raise RuntimeError(
                f"exported SID collision {collision_export} != final_collision {final_collision}")
        sid = _extend_collisions(raw_tokens, codebook_sizes)
        if len(np.unique(sid, axis=0)) != len(sid):
            raise RuntimeError("RecBole SID extension failed to make item codes unique")
        occupancy = level_occupancy(raw_tokens)
        OUTPUT_SID.parent.mkdir(parents=True, exist_ok=True)
        np.save(OUTPUT_SID, sid)
        payload = {str(item_id): [int(value) for value in row] for item_id, row in enumerate(sid)}
        OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        summary = {
            "issue": 527,
            "arm": ARM_NAME,
            "mechanism": "isocurv_prefix_curved_leaf_euclidean",
            "epochs": EPOCHS,
            "world_size": world_size,
            "single_card": single,
            "target_path": str(target.path),
            "target_digest": target.digest,
            "target_coverage": target.coverage,
            "raw_shape": list(raw_tokens.shape),
            "sid_shape": list(sid.shape),
            "collision": final_collision,
            "collision_export": collision_export,
            "raw_unique": final_raw_unique,
            "raw_total": int(len(raw_tokens)),
            "occupancy": occupancy,
            "unique_after_extend": int(len(np.unique(sid, axis=0))),
            "head_checkpoint": str(head_path),
            "head_sha256": head_meta["head_sha256"],
            "head_meta": str(head_meta_path),
            "audit_loss": head_meta["audit_loss"],
            "audit_swap_delta": head_meta["audit_swap_delta"],
            "curvature_stats": head_meta["curvature_stats"],
            "chart_radius_h": head_meta["chart_radius_h"],
            "chart_radius_y": head_meta["chart_radius_y"],
            "chart_max_rank_diff": chart_max_rank_diff,
            "head_max_rank_diff": head_max_rank_diff,
            "curvature_stats": head_meta["curvature_stats"],
        }
        (RESULT_DIR / "graphcoord_summary.json").write_text(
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
    raise RuntimeError("four-card Stage2 must be launched by tools/research/stage2/launcher.py")


if __name__ == "__main__":
    _launch_via_torchrun()

