"""Train the SimCIT contrastive residual tokenizer and export HG-Rec SIDs.

Issue #965: the tokenizer has no decoder and no reconstruction/commitment loss;
one NT-Xent loss trains the encoder, projection head and the shared codebook.
The frozen Stage2 recipe still owns paths, the single-card batch, seed, epochs and
the export format.
"""
from __future__ import annotations

import json
import math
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
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset, DistributedSampler

from model import RQVAE
from train_config import load_train_config


def _repository_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if all((parent / marker).is_dir()
               for marker in ("stage2_RQ-VAE", "results", "stage1_GeneEmbedding")):
            return parent
    raise RuntimeError("cannot locate the repository root above " + str(here))


REPO_ROOT = _repository_root()
ARM_NAME = "TIGER_2018_simcit_rq"
RESULT_DIR = REPO_ROOT / "results" / "stage2_RQ-VAE" / ARM_NAME
EMBEDDING_FILE = REPO_ROOT / "stage1_GeneEmbedding" / "output_2018" / "sentence_t5.npy"
TRAIN_FILE = REPO_ROOT / "results" / "stage0_build_parquet_2018" / "train.parquet"
OUTPUT_SID = RESULT_DIR / "sids_for_hgrec.npy"
OUTPUT_JSON = RESULT_DIR / "item_sids.json"
CHECKPOINT = RESULT_DIR / "rqvae_best.pth"
LOG_DIR = REPO_ROOT / "stage2_RQ-VAE" / ARM_NAME / "logs"
METRICS_PATH = LOG_DIR / "training_metrics.jsonl"

CONFIG_FILE = Path(__file__).resolve().with_name("config") / "train_config.json"
CONFIG = load_train_config(CONFIG_FILE)
EPOCHS = CONFIG.EPOCHS
BATCH_SIZE_PER_RANK = CONFIG.BATCH_SIZE_PER_RANK
LR = CONFIG.LR
WEIGHT_DECAY = CONFIG.WEIGHT_DECAY
HIDDEN_SIZES = tuple(CONFIG.HIDDEN_SIZES)
PROJECTION_HIDDEN = tuple(CONFIG.PROJECTION_HIDDEN)
CODEBOOK_NUM = CONFIG.CODEBOOK_NUM
CODEBOOK_SIZE = CONFIG.CODEBOOK_SIZE
CODEBOOK_DIM = CONFIG.CODEBOOK_DIM
TAU = CONFIG.TAU
ALPHA_INIT = CONFIG.ALPHA_INIT
ALPHA_FINAL = CONFIG.ALPHA_FINAL
GRADIENT_CLIP_NORM = CONFIG.GRADIENT_CLIP_NORM
SEED = CONFIG.SEED
NUM_WORKERS = CONFIG.NUM_WORKERS
EVAL_INTERVAL = CONFIG.EVAL_INTERVAL

SINGLE_GPU_ENV = "GENREC_SINGLE_GPU"
SINGLE_CARD_BATCH = 4096

_LAUNCHER = {
    "torchrun": str(Path(sys.executable).with_name("torchrun")),
    "script": os.path.abspath(__file__),
    "nproc": 4,
    "master_port": 50202,
    "log": str(LOG_DIR / "train_migrated.log"),
    "visible_dev": "0,1,2,3",
}

_metrics_lock = threading.Lock()
_metrics_truncated = False
_T0 = time.time()


def _record(rank: int, event: str, **fields) -> None:
    if rank != 0:
        return
    rec = {"event": event, "timestamp": time.time(),
           "wall_time_s": round(time.time() - _T0, 3)}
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
    path = Path(path)
    if path.suffix.lower() == ".npy":
        embeddings = np.asarray(np.load(path), dtype="float32")
    elif path.suffix.lower() in {".parquet", ".pq"}:
        frame = pd.read_parquet(path)
        embeddings = np.stack(frame["embedding"].to_numpy()).astype("float32", copy=False)
    else:
        raise ValueError("unsupported embedding file: " + str(path))
    if embeddings.ndim != 2 or not np.isfinite(embeddings).all():
        raise ValueError("invalid embedding matrix " + str(embeddings.shape))
    return embeddings


def _extend_collisions(tokens: np.ndarray, codebook_sizes: list[int]) -> np.ndarray:
    if tokens.ndim != 2 or tokens.shape[1] != len(codebook_sizes):
        raise ValueError("token shape disagrees with codebook sizes")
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
    return SimpleNamespace(
        hidden_sizes=HIDDEN_SIZES,
        projection_hidden=PROJECTION_HIDDEN,
        codebook_num=CODEBOOK_NUM,
        codebook_size=CODEBOOK_SIZE,
        codebook_dim=CODEBOOK_DIM,
        tau=TAU,
        alpha_init=ALPHA_INIT,
        alpha_final=ALPHA_FINAL,
    )


def initialize_weights(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)


def _named_parameters(model: nn.Module, prefixes: tuple[str, ...]) -> list[nn.Parameter]:
    raw = model.module if isinstance(model, DDP) else model
    return [parameter for name, parameter in raw.named_parameters()
            if parameter.requires_grad and name.startswith(prefixes)]


def _gradient_norm(loss: torch.Tensor, parameters: list[nn.Parameter]) -> float:
    if not loss.requires_grad or not parameters:
        return 0.0
    grads = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    total = 0.0
    for grad in grads:
        if grad is not None:
            total += float(grad.detach().pow(2).sum())
    return math.sqrt(total)


def train_epoch(model, loader, device, optimizer, scheduler, *, step0: int,
                total_steps: int, alpha_total_steps: int, grad_clip: float,
                audit: dict | None = None, audit_batches: int = 5) -> dict:
    model.train()
    raw = model.module if isinstance(model, DDP) else model
    total = 0.0
    steps = 0
    audit_left = int(audit_batches) if audit is not None else 0
    core = _named_parameters(model, ("encoder", "projection", "quantizer"))
    for row in loader:
        batch = row[0] if isinstance(row, (tuple, list)) else row
        batch = batch.to(device, non_blocking=True)
        step = step0 + steps
        alpha = raw.alpha_at(step, alpha_total_steps)
        optimizer.zero_grad(set_to_none=True)
        loss, _, _ = model(batch, alpha)
        if not torch.isfinite(loss):
            raise RuntimeError("SimCIT loss became non-finite at step %d" % step)
        if audit is not None and audit_left > 0:
            total_norm = _gradient_norm(loss, core)
            shares = {}
            for name, prefixes in (("encoder", ("encoder",)),
                                   ("projection", ("projection",)),
                                   ("quantizer", ("quantizer",))):
                norm = _gradient_norm(loss, _named_parameters(model, prefixes))
                shares[name] = norm / total_norm if total_norm > 0 else 0.0
            audit.setdefault("batches", []).append({
                "step": step,
                "alpha": alpha,
                "losses": {"contrastive": float(loss.detach())},
                "grad_norm_share": shares,
            })
            audit_left -= 1
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()
        total += float(loss.detach())
        steps += 1
    return {"loss": total / max(steps, 1), "steps": float(steps)}


def _visible_card_count() -> int:
    try:
        return max(1, int(torch.cuda.device_count()))
    except Exception:
        return 0


def _single_card_mode() -> bool:
    return os.environ.get(SINGLE_GPU_ENV) == "1"


def _launch_via_torchrun() -> None:
    if int(os.environ.get("RANK", -1)) >= 0:
        return
    if _visible_card_count() <= 1:
        os.environ[SINGLE_GPU_ENV] = "1"
        return
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(REPO_ROOT))
    from tools.research.stage2 import contract as stage2_contract
    from tools.research.stage2 import launcher as stage2_launcher
    env_extra = {
        "CUDA_VISIBLE_DEVICES": _LAUNCHER["visible_dev"],
        "NCCL_IB_DISABLE": "1",
        "NCCL_P2P_DISABLE": "1",
        "NCCL_SHM_DISABLE": "1",
        "NCCL_TIMEOUT": "3600",
        "TORCH_NCCL_BLOCKING_WAIT": "1",
    }
    rc = stage2_launcher.launch(
        entry=_LAUNCHER["script"], result_dir=RESULT_DIR,
        port=stage2_contract.STAGE2_PORT, world_size=int(_LAUNCHER["nproc"]),
        python=_LAUNCHER["torchrun"].rsplit("/", 1)[0] + "/python3.9",
        env_extra=env_extra)
    sys.exit(rc)


def main(scale_audit: dict | None = None) -> None:
    global BATCH_SIZE_PER_RANK
    if _single_card_mode():
        rank, world_size, local_rank = 0, 1, 0
        BATCH_SIZE_PER_RANK = SINGLE_CARD_BATCH
        if torch.cuda.is_available():
            torch.cuda.set_device(0)
            device = torch.device("cuda:0")
        else:
            device = torch.device("cpu")
        print("[single card] per-process batch %d" % BATCH_SIZE_PER_RANK, flush=True)
    elif "RANK" in os.environ and int(os.environ.get("RANK", -1)) >= 0:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        if world_size == 1:
            BATCH_SIZE_PER_RANK = SINGLE_CARD_BATCH
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank, world_size, local_rank = 0, 1, 0
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    set_seed(SEED + rank)
    embeddings = load_embeddings(EMBEDDING_FILE)
    all_embeddings = torch.from_numpy(embeddings)
    config = _tokenizer_config()
    model = RQVAE(config, in_dim=embeddings.shape[1]).to(device)
    initialize_weights(model)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank,
                    find_unused_parameters=False)

    dataset = TensorDataset(all_embeddings)
    sampler = (DistributedSampler(dataset, num_replicas=world_size, rank=rank,
                                  shuffle=True, seed=SEED, drop_last=False)
               if world_size > 1 else None)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE_PER_RANK,
                        shuffle=(sampler is None), sampler=sampler,
                        num_workers=NUM_WORKERS, pin_memory=device.type == "cuda",
                        persistent_workers=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps = max(1, EPOCHS * len(loader))
    # The paper's alpha schedule is a property of the frozen 1000-epoch budget;
    # a 1/50-epoch diagnostic must sample that schedule, not compress it.
    alpha_total_steps = max(1, CONFIG.EPOCHS * len(loader))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    steps_per_epoch = max(1, len(loader))
    raw_module = model.module if isinstance(model, DDP) else model

    if rank == 0:
        print(f"[SimCIT] device={device} items={len(all_embeddings)} "
              f"world_size={world_size} batch={BATCH_SIZE_PER_RANK}", flush=True)
        _record(rank, "train_start", config_sha256=CONFIG.sha256,
                config_path=CONFIG.path, epochs=EPOCHS,
                batch_size_per_rank=BATCH_SIZE_PER_RANK,
                total_batch_size=BATCH_SIZE_PER_RANK * world_size, lr=LR,
                weight_decay=WEIGHT_DECAY, hidden_sizes=list(HIDDEN_SIZES),
                projection_hidden=list(PROJECTION_HIDDEN),
                codebook_num=CODEBOOK_NUM, codebook_size=CODEBOOK_SIZE,
                codebook_dim=CODEBOOK_DIM, codebook_shared=False,
                tau=TAU, alpha_init=ALPHA_INIT, alpha_final=ALPHA_FINAL,
                gradient_clip_norm=GRADIENT_CLIP_NORM,
                optimizer="Adam", seed=SEED, num_workers=NUM_WORKERS,
                eval_interval=EVAL_INTERVAL, early_stop="disabled",
                steps_per_epoch=steps_per_epoch, total_steps=total_steps,
                alpha_total_steps=alpha_total_steps,
                per_batch_optimizer_step=True, scheduler="LambdaLR(constant)",
                loss_terms=["contrastive"], reconstruction=False,
                quantization_loss=False, commitment_loss=False)

    # Standardise the encoder latent, then KMeans-init the per-level codebooks.
    with torch.no_grad():
        raw_module.set_input_scale(all_embeddings.to(device))
        raw_module.init_codebook(all_embeddings.to(device), seed=SEED)
    if world_size > 1:
        dist.barrier()

    final_collision = float("inf")
    final_raw_unique = 0
    global_step = 0
    for epoch in range(1, EPOCHS + 1):
        if sampler is not None:
            sampler.set_epoch(epoch - 1)
        epoch_t0 = time.time()
        stats = train_epoch(model, loader, device, optimizer, scheduler,
                            step0=global_step, total_steps=total_steps,
                            alpha_total_steps=alpha_total_steps,
                            grad_clip=GRADIENT_CLIP_NORM,
                            audit=scale_audit if epoch == 1 else None)
        global_step += int(stats["steps"])
        epoch_time_s = round(time.time() - epoch_t0, 3)
        alpha_end = raw_module.alpha_at(max(0, global_step - 1), alpha_total_steps)
        local_loss = torch.tensor(float(stats["loss"]), device=device)
        if world_size > 1:
            dist.all_reduce(local_loss, op=dist.ReduceOp.SUM)
        avg_loss = float(local_loss.item()) / max(world_size, 1)
        cur_lr = optimizer.param_groups[0]["lr"]

        if epoch % EVAL_INTERVAL != 0 and epoch != EPOCHS:
            if rank == 0:
                print(f"[SimCIT] epoch={epoch} loss={avg_loss:.6f} "
                      f"alpha={alpha_end:.2e} lr={cur_lr:.2e} time={epoch_time_s}s",
                      flush=True)
                _record(rank, "train", epoch=epoch, loss=avg_loss,
                        contrastive=avg_loss, lr=cur_lr, alpha=alpha_end,
                        epoch_time_s=epoch_time_s,
                        cumulative_time_s=round(time.time() - _T0, 3))
            continue

        model.eval()
        if rank == 0:
            with torch.no_grad():
                tokens = raw_module.get_indices(all_embeddings.to(device)).cpu().numpy().astype(np.int64)
            unique = int(len(np.unique(tokens, axis=0)))
            final_collision = 1.0 - unique / len(tokens)
            final_raw_unique = unique
            print(f"[SimCIT] epoch={epoch} loss={avg_loss:.6f} unique={unique}/{len(tokens)} "
                  f"collision={final_collision:.6f} alpha={alpha_end:.2e} time={epoch_time_s}s",
                  flush=True)
            _record(rank, "train", epoch=epoch, loss=avg_loss, contrastive=avg_loss,
                    lr=cur_lr, alpha=alpha_end, epoch_time_s=epoch_time_s,
                    cumulative_time_s=round(time.time() - _T0, 3),
                    raw_unique=unique, raw_total=len(tokens),
                    collision=final_collision)
        if world_size > 1:
            dist.barrier()
        model.train()

    if rank == 0:
        final_state = {name: value.detach().cpu().clone()
                       for name, value in raw_module.state_dict().items()}
        CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": final_state,
            "epoch": EPOCHS,
            "collision": final_collision,
            "selection": "final_epoch",
            "mechanism": "simcit",
            "simcit": {"tau": TAU, "alpha_init": ALPHA_INIT,
                       "alpha_final": ALPHA_FINAL, "codebook_shared": False,
                       "projection_hidden": list(PROJECTION_HIDDEN)},
        }, CHECKPOINT)
        _record(rank, "ckpt_saved", epoch=EPOCHS, path=str(CHECKPOINT),
                reason="final_epoch", collision=final_collision,
                raw_unique=final_raw_unique)
        raw_module.eval()
        with torch.no_grad():
            tokens = raw_module.get_indices(all_embeddings.to(device)).cpu().numpy().astype(np.int64)
        sid = _extend_collisions(tokens, [CODEBOOK_SIZE] * CODEBOOK_NUM)
        if len(np.unique(sid, axis=0)) != len(sid):
            raise RuntimeError("SID extension failed to make item codes unique")
        OUTPUT_SID.parent.mkdir(parents=True, exist_ok=True)
        np.save(OUTPUT_SID, sid)
        payload = {str(item_id): [int(value) for value in row]
                   for item_id, row in enumerate(sid)}
        OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[SimCIT] exported raw_shape={tokens.shape} sid_shape={sid.shape} "
              f"unique={len(np.unique(sid, axis=0))} -> {OUTPUT_SID}", flush=True)
        _record(rank, "train_end", total_wall_time_s=round(time.time() - _T0, 3),
                final_collision=final_collision, checkpoint_selection="final_epoch",
                sid_shape=list(sid.shape), output_sid=str(OUTPUT_SID),
                output_json=str(OUTPUT_JSON),
                unique_after_extend=len(np.unique(sid, axis=0)))

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    _launch_via_torchrun()
    main()
