"""TIGER + the historical Iter48 behaviour-contrastive mechanism (arm C).

Arm C isolates the iter48 mechanism (commit 348aed182) on top of the current
TIGER recipe. Everything the current baseline fixes stays fixed: 3000 epochs,
the deduplicated-item batch, AdamW warmup + linear decay, codebook sizes and
KMeans init, seed 42, 1024 items per rank. `model/` is byte-identical to the
baseline, so L1/L2 argmin and L3 global Sinkhorn are unchanged.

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
from curvature_pairs import curvature_guided_pairs

# Issue #290: the pre-registered positive-replacement ratio (the curvature-guided candidates).
POSITIVE_CURVATURE_RATIO = 0.0


# === Paths (CLAUDE.md 19b0): derived from the repo marker, never absolute ===
ARM_NAME = "TIGER_2018_auxH_rq"
ARM_VARIANT = "AUXHIST"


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
# Issue #312: the conditional L2 auxiliary branch. Labels/legal candidates come from the
# frozen reference SID (AUX_TABLE_312.npz); the per-sample weight column differs between the
# two arms (w_curv vs w_cooc), matched within strata. The coefficient is calibrated in
# CALIBRATION_312.json (training data only, shared by both arms).
AUX_TABLE = REPO_ROOT / "results" / "research" / "issue312" / "AUX_TABLE_312.npz"
AUX_PRIOR = REPO_ROOT / "results" / "research" / "issue316" / "PRIOR_316.npz"
AUX_DONORS = REPO_ROOT / "results" / "research" / "issue317" / "DONORS_317_train.npz"
AUX_HISTORY = REPO_ROOT / "results" / "research" / "issue319" / "HISTORY_319.npz"
AUX_LAMBDA_C = 1.0
AUX_CALIBRATION = REPO_ROOT / "results" / "research" / "issue312" / "CALIBRATION_312.json"
AUX_ITEMS = 9922
AUX_WEIGHT = "w_curv"
AUX_EMB_DIM = 32
AUX_HIDDEN = 128

GRADIENT_CLIP_NORM  = 1.0
OPTIMIZER           = "AdamW"
SEED                = 42
NUM_WORKERS         = 0  # 2026-09-24: 0 防 DDP fork storm (4 rank × 4 worker = 16 子进程在 barrier 后挂死)
EVAL_INTERVAL       = 50
# === 唯一新增机制: 历史 Iter48 (348aed182) 行为对比监督 ===
# 权重上限与温度沿用历史值; ramp 从 epoch RAMP_START_EPOCH 起线性升到
# BEHAVIOR_WEIGHT_MAX, 对应历史 20k/40k global step 的后半程。
BEHAVIOR_WEIGHT_MAX     = 0.20
BEHAVIOR_TEMPERATURE    = 0.07
RAMP_START_EPOCH        = 500    # half the 1000-epoch budget, same fraction as the 3000-epoch recipe
PAIR_BATCH_SIZE_PER_RANK = 2048   # Issue #290: the historical per-rank pair pool (the contrastive candidate set; a single global CE over 8192 is NOT the 4-rank average)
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


def behavior_weight(epoch: int) -> float:
    """iter48's delayed ramp, re-expressed in epochs over the 3000-epoch budget."""
    span = max(EPOCHS - RAMP_START_EPOCH, 1)
    alpha = min(max((epoch - RAMP_START_EPOCH) / span, 0.0), 1.0)
    return BEHAVIOR_WEIGHT_MAX * alpha


class TransitionPairs(torch.utils.data.Dataset):
    """The full ``history[-1] -> target`` stream, duplicates kept (iter48)."""

    def __init__(self, train_frame: pd.DataFrame) -> None:
        pairs: list[tuple[int, int]] = []
        for history, target in zip(
            train_frame["seen_history"].to_numpy(),
            train_frame["target"].to_numpy(dtype=np.int64),
        ):
            if history is None or len(history) == 0:
                continue
            pairs.append((int(history[-1]), int(target)))
        if not pairs:
            raise ValueError("Training parquet contains no history-target pairs")
        self.pairs = torch.tensor(pairs, dtype=torch.long)

    def __len__(self) -> int:
        return int(self.pairs.shape[0])

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.pairs[index]


def _residuals_with_trace(
    raw_module: RQVAE, embeddings: torch.Tensor
) -> torch.Tensor:
    """Per-level pre-quantization residuals, matching iter48's ResidualTraceRQLayer.

    ``model/`` stays byte-identical to the baseline, so the trace is produced by
    walking the unchanged quantizer stack rather than by patching it.
    """
    residual = raw_module.encoder(embeddings)
    traces = [residual]
    for vq_layer in raw_module.rq.vq_layers:
        quant, _, _, _ = vq_layer(residual)
        residual = residual - quant
        traces.append(residual)
    # iter48 records the residual *entering* each level; drop the final remainder.
    return torch.stack(traces[: raw_module.rq.codebook_num], dim=0)


def behavior_contrastive_loss(
    residuals: torch.Tensor,
    source_ids: torch.Tensor,
    target_ids: torch.Tensor,
) -> torch.Tensor:
    """iter48's three-level contrastive loss over residual vectors.

    ``residuals`` holds the pair batch with sources in the first half and
    targets in the second half, exactly as iter48 fed
    ``cat(source_emb, target_emb)`` through the quantizer.
    """
    batch_size = int(source_ids.shape[0])
    losses: list[torch.Tensor] = []
    for level in range(residuals.shape[0]):
        source = residuals[level, :batch_size]
        candidates = residuals[level, batch_size:]
        # Issue #178: the pair's own curvature replaces the Euclidean cdist; GEOMETRY_OFF restores R48 bit for bit.
        from model import r48k_geometry as _r48k
        distances = _r48k.behaviour_distances(
            source, candidates, _r48k.kappa_of(source_ids), _r48k.kappa_of(target_ids)
        )
        logits = -distances / BEHAVIOR_TEMPERATURE
        # iter48's filter: drop candidates sharing the anchor's own target, then
        # keep only rows whose source and target differ.
        duplicate_targets = target_ids[:, None].eq(target_ids[None, :])
        duplicate_targets.fill_diagonal_(False)
        logits = logits.masked_fill(duplicate_targets, -torch.inf)
        valid = source_ids.ne(target_ids)
        if bool(valid.any()):
            labels = torch.arange(batch_size, device=source_ids.device)
            losses.append(F.cross_entropy(logits[valid], labels[valid]))
    if not losses:
        return residuals.sum() * 0.0
    return torch.stack(losses).mean()


def _aux_setup():
    import json as _json
    table = np.load(AUX_TABLE)
    keys = torch.from_numpy(table["pair_keys"].astype(np.int64))
    order = torch.argsort(keys)
    calibration = _json.loads(AUX_CALIBRATION.read_text())
    prior = np.load(AUX_PRIOR)
    log_prior = torch.from_numpy(prior["log_prior"].astype(np.float32))
    log_prior.requires_grad_(False)
    donors = np.load(AUX_DONORS)
    donor_order = np.argsort(donors["pair_keys"], kind="stable")
    donor_anchor = torch.from_numpy(donors["donor_anchor"].astype(np.int64)[donor_order])
    history = np.load(AUX_HISTORY)
    history_order = np.argsort(history["pair_keys"], kind="stable")
    return {"keys": keys[order],
            "donor_anchor": donor_anchor,
            "history_ids": torch.from_numpy(history["history_ids"].astype(np.int64)[history_order]),
            "history_mask": torch.from_numpy(history["history_mask"].astype(np.int64)[history_order]),
            "donor_history": torch.from_numpy(history["donor_history"].astype(np.int64)[history_order]),
            "donor_history_mask": torch.from_numpy(history["donor_mask"].astype(np.int64)[history_order]),
            "l1": torch.from_numpy(table["l1"].astype(np.int64)[order]),
            "l2": torch.from_numpy(table["l2"].astype(np.int64)[order]),
            "w": torch.from_numpy(table[AUX_WEIGHT][order]),
            "legal": torch.from_numpy(table["legal"]),
            "log_prior": log_prior,
            "lambda": float(calibration["lambda"])}


class _AuxHead(nn.Module):
    """h(anchor encoder output) + e(given L1) -> L2 logits; training-only."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.emb = nn.Embedding(256, AUX_EMB_DIM)
        self.net = nn.Sequential(nn.Linear(in_dim + AUX_EMB_DIM, AUX_HIDDEN), nn.ReLU(),
                                 nn.Linear(AUX_HIDDEN, 256))

    def forward(self, h, l1):
        return self.net(torch.cat([h, self.emb(l1)], dim=-1))


def aux_l2_branch(h_anchor, source_ids, target_ids, head, encoder=None, all_embeddings=None):
    """Conditional L2 CE over the legal L2 codes of the given L1, per-sample weighted.

    Issue #314: the auxiliary input is detached -- the head trains, the encoder does not.
    Issue #317: a pairwise contrast requires the real history to score the true L2 above a
    matched permuted history; both encoder inputs are detached.
    """
    h_anchor = h_anchor.detach()
    keys = (source_ids.detach().cpu().to(torch.int64) * AUX_ITEMS
            + target_ids.detach().cpu().to(torch.int64))
    position = torch.searchsorted(_AUX["keys"], keys)
    position = position.clamp(max=len(_AUX["keys"]) - 1)
    found = _AUX["keys"][position] == keys
    if not bool(found.any()):
        return h_anchor.sum() * 0.0
    rows = torch.nonzero(found, as_tuple=False).flatten()
    device = h_anchor.device
    l1 = _AUX["l1"][position[rows]].to(device)
    l2 = _AUX["l2"][position[rows]].to(device)
    weights = _AUX["w"][position[rows]].to(device)
    hist_ids = _AUX["history_ids"][position[rows]].to(device)
    hist_mask = _AUX["history_mask"][position[rows]].to(device).float()
    h_items = encoder(all_embeddings[hist_ids.reshape(-1).cpu()].to(device)).detach()
    h_items = h_items.view(len(rows), hist_ids.shape[1], -1)
    h_pooled = ((h_items * hist_mask.unsqueeze(-1)).sum(dim=1)
                / hist_mask.sum(dim=1).clamp_min(1.0).unsqueeze(-1))
    logits = head(h_pooled, l1)
    logits = logits + _AUX["log_prior"][l1.cpu()].to(device)
    legal = _AUX["legal"][l1.cpu()].to(device)
    logits = logits.masked_fill(~legal, -1e9)
    ce = F.cross_entropy(logits, l2, reduction="none")
    loss = (weights * ce).sum() / weights.sum().clamp_min(1e-8)
    if encoder is not None and all_embeddings is not None:
        donor = _AUX["donor_anchor"][position[rows]]
        has_donor = donor >= 0
        if bool(has_donor.any()):
            donor_rows = donor[has_donor].to(device)
            d_ids = _AUX["donor_history"][position[rows][has_donor]].to(device)
            d_mask = _AUX["donor_history_mask"][position[rows][has_donor]].to(device).float()
            d_items = encoder(all_embeddings[d_ids.reshape(-1).cpu()].to(device)).detach()
            d_items = d_items.view(d_ids.shape[0], d_ids.shape[1], -1)
            h_donor = ((d_items * d_mask.unsqueeze(-1)).sum(dim=1)
                       / d_mask.sum(dim=1).clamp_min(1.0).unsqueeze(-1))
            l1_d = l1[has_donor]
            l2_d = l2[has_donor]
            legal_d = legal[has_donor]
            logits_d = head(h_donor, l1_d) + _AUX["log_prior"][l1_d.cpu()].to(device)
            logits_d = logits_d.masked_fill(~legal_d, -1e9)
            logp_real = F.log_softmax(logits[has_donor], dim=1).gather(
                1, l2_d.unsqueeze(1)).squeeze(1)
            logp_perm = F.log_softmax(logits_d, dim=1).gather(
                1, l2_d.unsqueeze(1)).squeeze(1)
            loss = loss + AUX_LAMBDA_C * (-F.logsigmoid(logp_real - logp_perm).mean())
    return loss

_AUX = _aux_setup()
_AUX_LAMBDA = _AUX["lambda"]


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
    # iter48's full transition stream, drawn by its own sampler so the item
    # batch above keeps exactly the rows, order and Sinkhorn balancing the
    # baseline sees.
    pair_dataset, pair_manifest = curvature_guided_pairs(
        train_frame, POSITIVE_CURVATURE_RATIO,
        cache_dir=REPO_ROOT / "results" / "research" / "issue290" / "selection_cache")
    pair_manifest['arm'] = ARM_NAME
    config = _tokenizer_config()
    model = RQVAE(config, in_dim=embeddings.shape[1]).to(device)
    if XAVIER_INIT:
        initialize_tiger_weights(model)
    model.aux = _AuxHead(in_dim=CODEBOOK_DIM).to(device)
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

    # Independent sampler: a different seed offset keeps the pair stream from
    # being phase-locked to the item stream.
    pair_sampler = (
        DistributedSampler(
            pair_dataset, num_replicas=world_size, rank=rank,
            shuffle=True, seed=SEED + 1, drop_last=False,
        )
        if world_size > 1
        else None
    )
    pair_loader = DataLoader(
        pair_dataset,
        batch_size=PAIR_BATCH_SIZE_PER_RANK,
        shuffle=(pair_sampler is None),
        sampler=pair_sampler,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
        persistent_workers=False,
        drop_last=False,
    )
    pair_cycle = cycle(pair_loader)

    if OPTIMIZER.lower() == "adagrad":
        optimizer = torch.optim.Adagrad(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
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
        print(f"[RecBole RQ-VAE] config: epochs={EPOCHS} batch_size_per_rank={BATCH_SIZE_PER_RANK} total_batch={BATCH_SIZE_PER_RANK*world_size} lr={LR}", flush=True)
        _record(rank, "pair_sampling", **pair_manifest)
        _record(rank, "train_start", epochs=EPOCHS, batch_size_per_rank=BATCH_SIZE_PER_RANK, total_batch_size=BATCH_SIZE_PER_RANK*world_size, lr=LR, weight_decay=WEIGHT_DECAY, hidden_sizes=list(HIDDEN_SIZES), codebook_num=CODEBOOK_NUM, codebook_size=list(CODEBOOK_SIZE), codebook_dim=CODEBOOK_DIM, beta=BETA, vq_type=VQ_TYPE, ema_decay=EMA_DECAY, sk_epsilon=SK_EPSILON, sk_iters=SK_ITERS, pca_dim=PCA_DIM, xavier_init=XAVIER_INIT, warmup_epochs=WARMUP_EPOCHS, gradient_clip_norm=GRADIENT_CLIP_NORM, optimizer=OPTIMIZER, seed=SEED, num_workers=NUM_WORKERS, eval_interval=EVAL_INTERVAL, early_stop="disabled", all_items=len(all_embeddings), train_items=len(train_embeddings), embedding_shape=list(embeddings.shape), world_size=world_size, mechanism="iter48_residual_contrastive", behavior_weight_max=BEHAVIOR_WEIGHT_MAX, behavior_temperature=BEHAVIOR_TEMPERATURE, behavior_ramp_start_epoch=RAMP_START_EPOCH, pair_batch_size_per_rank=PAIR_BATCH_SIZE_PER_RANK, transition_pairs=len(pair_dataset), pair_sampler_seed=SEED + 1, source="348aed182")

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
        if pair_sampler is not None:
            pair_sampler.set_epoch(epoch - 1)
        model.train()
        losses: list[float] = []
        recons: list[float] = []
        behaviors: list[float] = []
        epoch_weight = behavior_weight(epoch)
        _epoch_t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        n_chunks = max(1, len(loader))
        behavior_loss = torch.zeros((), device=device)
        if epoch_weight > 0.0:
            # one pair batch per epoch: the historical per-rank contrastive pool
            pairs = next(pair_cycle).to(device, non_blocking=True)
            source_ids, target_ids = pairs[:, 0], pairs[:, 1]
            pair_batch = all_embeddings[
                torch.cat((source_ids, target_ids)).cpu()
            ].to(device, non_blocking=True)
            residuals = _residuals_with_trace(raw_module, pair_batch)
            behavior_loss = behavior_contrastive_loss(
                residuals, source_ids, target_ids
            )
            aux_loss = aux_l2_branch(
                residuals[0][: source_ids.shape[0]], source_ids, target_ids, raw_module.aux,
                raw_module.encoder, all_embeddings
            )
        for (batch,) in loader:
            batch = batch.to(device, non_blocking=True)
            reconstructed, quant_loss, _, _ = model(batch)
            # === DDP 包装下, 通过 .module 调 compute_loss (避免 DDP all_reduce 干扰) ===
            loss, recon_loss = raw_module.compute_loss(batch, reconstructed, quant_loss)
            if not torch.isfinite(loss):
                raise RuntimeError(f"RQ-VAE loss became non-finite at epoch {epoch}")
            # the four-rank mean = the mean of the per-rank batch means
            (loss / n_chunks).backward()
            losses.append(float(loss.detach()))
            recons.append(float(recon_loss.detach()))
        if epoch_weight > 0.0:
            ((epoch_weight * behavior_loss) + (_AUX_LAMBDA * aux_loss)).backward()
        if GRADIENT_CLIP_NORM > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
        optimizer.step()
        scheduler.step()
        behaviors.append(float(behavior_loss.detach()))
        epoch_time_s = round(time.time() - _epoch_t0, 3)

        # === DDP all_reduce: 跨 rank 求平均 loss / recon ===
        local_loss = torch.tensor(float(np.mean(losses)) if losses else 0.0, device=device)
        local_recon = torch.tensor(float(np.mean(recons)) if recons else 0.0, device=device)
        local_behavior = torch.tensor(float(np.mean(behaviors)) if behaviors else 0.0, device=device)
        if world_size > 1:
            dist.all_reduce(local_loss, op=dist.ReduceOp.SUM)
            dist.all_reduce(local_recon, op=dist.ReduceOp.SUM)
            dist.all_reduce(local_behavior, op=dist.ReduceOp.SUM)
        avg_loss = float(local_loss.item()) / max(world_size, 1)
        avg_recon = float(local_recon.item()) / max(world_size, 1)
        avg_behavior = float(local_behavior.item()) / max(world_size, 1)
        cur_lr = optimizer.param_groups[0]["lr"]

        # === 非 eval 间隔: 只 log train 行 ===
        if epoch % EVAL_INTERVAL != 0 and epoch != EPOCHS:
            if rank == 0:
                print(f"[RQ-VAE] epoch={epoch} loss={avg_loss:.8f} recon={avg_recon:.8f} beh={avg_behavior:.6f} w={epoch_weight:.3f} lr={cur_lr:.3e} time={epoch_time_s}s", flush=True)
                _record(rank, "train", epoch=epoch, loss=avg_loss, recon=avg_recon, behavior_contrastive=avg_behavior, behavior_weight=epoch_weight, lr=cur_lr, epoch_time_s=epoch_time_s, cumulative_time_s=round(time.time() - _T0, 3))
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
                    rank, "train", epoch=epoch, loss=avg_loss, recon=avg_recon, behavior_contrastive=avg_behavior, behavior_weight=epoch_weight, lr=cur_lr,
                    epoch_time_s=epoch_time_s,
                    cumulative_time_s=round(time.time() - _T0, 3),
                    raw_unique=raw_unique, raw_total=len(raw_tokens), collision=collision_v,
                )
                if epoch in (400, 500, 520, 550):
                    _snapshot = {name: value.detach().cpu().clone()
                                 for name, value in raw_module.state_dict().items()
                                 if not name.startswith("aux.")}
                    torch.save({"state_dict": _snapshot, "epoch": epoch},
                               CHECKPOINT.parent / ("rqvae_epoch%d.pth" % epoch))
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
            if not name.startswith("aux.")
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
        torch.save(raw_module.aux.state_dict(), CHECKPOINT.parent / "aux_head.pth")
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
