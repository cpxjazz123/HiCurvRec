"""Train the GrIS RQ-GAE tokenizer (APPNP graph input + graph reconstruction).

Issue #969. The RQ core is the frozen RQ-VAE (hard nearest, residual chain,
STE, commitment/codebook, 3x256x32, KMeans init, SID export); the graph changes
only the encoder input (offline APPNP propagation) and adds ``beta * L_graph``.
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

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import gris
from distances import build_distance
from losses import build_loss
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
ARM_NAME = "TIGER_2018_grisrq_rq"
RESULT_DIR = REPO_ROOT / "results" / "stage2_RQ-VAE" / ARM_NAME
EMBEDDING_FILE = REPO_ROOT / "stage1_GeneEmbedding" / "output_2018" / "sentence_t5.npy"
OUTPUT_SID = RESULT_DIR / "sids_for_hgrec.npy"
OUTPUT_JSON = RESULT_DIR / "item_sids.json"
CHECKPOINT = RESULT_DIR / "rqvae_best.pth"
LOG_DIR = REPO_ROOT / "stage2_RQ-VAE" / ARM_NAME / "logs"
METRICS_PATH = LOG_DIR / "training_metrics.jsonl"

CONFIG_FILE = Path(__file__).resolve().with_name("config") / "train_config.json"
CONFIG = load_train_config(CONFIG_FILE)
CRITERION = build_loss(CONFIG)
DISTANCE = build_distance(CONFIG)
EPOCHS = CONFIG.EPOCHS
BATCH_SIZE_PER_RANK = CONFIG.BATCH_SIZE_PER_RANK
LR = CONFIG.LR
WEIGHT_DECAY = CONFIG.WEIGHT_DECAY
HIDDEN_SIZES = tuple(CONFIG.HIDDEN_SIZES)
CODEBOOK_NUM = CONFIG.CODEBOOK_NUM
CODEBOOK_SIZE = tuple(CONFIG.CODEBOOK_SIZE)
CODEBOOK_DIM = CONFIG.CODEBOOK_DIM
BETA = CONFIG.BETA
VQ_TYPE = CONFIG.VQ_TYPE
EMA_DECAY = CONFIG.EMA_DECAY
SK_EPSILON = CONFIG.SK_EPSILON
SK_ITERS = CONFIG.SK_ITERS
PCA_DIM = CONFIG.PCA_DIM
XAVIER_INIT = CONFIG.XAVIER_INIT
WARMUP_EPOCHS = CONFIG.WARMUP_EPOCHS
GRADIENT_CLIP_NORM = CONFIG.GRADIENT_CLIP_NORM
OPTIMIZER = CONFIG.OPTIMIZER
SEED = CONFIG.SEED
NUM_WORKERS = CONFIG.NUM_WORKERS
EVAL_INTERVAL = CONFIG.EVAL_INTERVAL
GRAPH_ALPHA = CONFIG.GRAPH_ALPHA
GRAPH_STEPS = CONFIG.GRAPH_STEPS
GRAPH_TAU = CONFIG.GRAPH_TAU
GRAPH_BETA = CONFIG.GRAPH_BETA
NUM_ANCHORS = CONFIG.NUM_ANCHORS
USE_GRAPH = CONFIG.USE_GRAPH
INPUT_STANDARDIZE = CONFIG.INPUT_STANDARDIZE
REFIT_INTERVAL = CONFIG.REFIT_INTERVAL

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
        raise ValueError("invalid embedding matrix")
    return embeddings


def maybe_apply_pca(embeddings: np.ndarray, pca_dim: int, seed: int) -> np.ndarray:
    if pca_dim <= 0:
        return embeddings
    from sklearn.decomposition import PCA
    return PCA(n_components=pca_dim, whiten=True, random_state=seed).fit_transform(
        embeddings).astype("float32", copy=False)


def _extend_collisions(tokens: np.ndarray, sizes: list[int]) -> np.ndarray:
    groups: dict[tuple[int, ...], list[int]] = {}
    for item_id, row in enumerate(tokens.tolist()):
        groups.setdefault(tuple(int(value) for value in row), []).append(item_id)
    offsets = np.cumsum([0, *sizes], dtype=np.int64)
    result = np.empty((len(tokens), tokens.shape[1] + 1), dtype=np.int64)
    for row, ids in groups.items():
        for occurrence, item_id in enumerate(ids):
            result[item_id, :-1] = np.asarray(row, dtype=np.int64)
            result[item_id, -1] = int(offsets[-1] + occurrence)
    return result


def _tokenizer_config() -> SimpleNamespace:
    sizes = list(CODEBOOK_SIZE)
    if len(sizes) == 1:
        sizes *= CODEBOOK_NUM
    if len(sizes) != CODEBOOK_NUM:
        raise ValueError("CODEBOOK_SIZE must hold one size or one per level")
    return SimpleNamespace(
        hidden_sizes=HIDDEN_SIZES, codebook_num=CODEBOOK_NUM,
        codebook_size=tuple(sizes), codebook_dim=CODEBOOK_DIM, dropout=0.0,
        beta=BETA, vq_type=VQ_TYPE, ema_decay=EMA_DECAY, fix_code_embs=False,
        sk_epsilon=SK_EPSILON, sk_iters=SK_ITERS)


def initialize_weights(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)


def _named_parameters(model: nn.Module, prefixes: tuple[str, ...]) -> list[nn.Parameter]:
    raw = model.module if isinstance(model, DDP) else model
    return [p for name, p in raw.named_parameters()
            if p.requires_grad and name.startswith(prefixes)]


def _gradient_norm(loss: torch.Tensor, parameters: list[nn.Parameter]) -> float:
    if not loss.requires_grad or not parameters:
        return 0.0
    grads = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    return math.sqrt(sum(float(g.detach().pow(2).sum()) for g in grads if g is not None))


class GraphDataset(Dataset):
    def __init__(self, embeddings: torch.Tensor, item_ids: torch.Tensor) -> None:
        self.embeddings = embeddings
        self.item_ids = item_ids

    def __len__(self) -> int:
        return len(self.item_ids)

    def __getitem__(self, index: int):
        return self.embeddings[index], self.item_ids[index]


def train_epoch(model, loader, device, optimizer, scheduler, graph, *, step0: int,
                total_steps: int, grad_clip: float, graph_beta: float,
                audit: dict | None = None, audit_batches: int = 5) -> dict:
    model.train()
    totals = {"loss": 0.0, "reconstruction": 0.0, "quantization": 0.0, "graph": 0.0}
    steps = 0
    audit_left = int(audit_batches) if audit is not None else 0
    core = _named_parameters(model, ("encoder", "rq", "decoder"))
    for embeddings, item_ids in loader:
        embeddings = embeddings.to(device, non_blocking=True)
        item_ids = item_ids.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        reconstructed, quant_parts, _, _, quantized = model(
            embeddings, return_quantized=True)
        rq_loss, components = CRITERION(reconstructed, embeddings, quant_parts)
        graph_term = (gris.graph_loss(quantized, item_ids, graph, GRAPH_TAU, NUM_ANCHORS)
                      if graph_beta > 0 else rq_loss.new_zeros(()))
        loss = rq_loss + graph_beta * graph_term
        if not torch.isfinite(loss):
            raise RuntimeError("GrIS loss became non-finite at step %d" % (step0 + steps))
        if audit is not None and audit_left > 0:
            terms = {"reconstruction": components["reconstruction"],
                     "quantization": components["quantization"],
                     "graph": graph_term}
            total_norm = _gradient_norm(loss, core)
            shares = {}
            for name, term in terms.items():
                norm = _gradient_norm(term, core)
                shares[name] = norm / total_norm if total_norm > 0 else 0.0
            audit.setdefault("batches", []).append({
                "step": step0 + steps,
                "losses": {name: float(term.detach()) for name, term in terms.items()},
                "grad_norm_share": shares,
            })
            audit_left -= 1
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()
        totals["loss"] += float(loss.detach())
        totals["reconstruction"] += float(components["reconstruction"].detach())
        totals["quantization"] += float(components["quantization"].detach())
        totals["graph"] += float(graph_term.detach())
        steps += 1
    steps = max(steps, 1)
    return {key: value / steps for key, value in totals.items()} | {"steps": float(steps)}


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
    env_extra = {"CUDA_VISIBLE_DEVICES": _LAUNCHER["visible_dev"],
                 "NCCL_IB_DISABLE": "1", "NCCL_P2P_DISABLE": "1",
                 "NCCL_SHM_DISABLE": "1", "NCCL_TIMEOUT": "3600",
                 "TORCH_NCCL_BLOCKING_WAIT": "1"}
    sys.exit(stage2_launcher.launch(
        entry=_LAUNCHER["script"], result_dir=RESULT_DIR,
        port=stage2_contract.STAGE2_PORT, world_size=int(_LAUNCHER["nproc"]),
        python=_LAUNCHER["torchrun"].rsplit("/", 1)[0] + "/python3.9",
        env_extra=env_extra))



def build_fused_input(embeddings: np.ndarray, graph: dict):
    """Offline APPNP graph input (fused), standardised like the trainer.

    The propagation runs on CPU: CUDA sparse SpMM accumulates in a
    non-deterministic order, which made the pre-run determinism gate see
    different first batches across identical runs (Issue #995).  The operator
    and its arithmetic are unchanged; only the execution device is pinned.
    """
    cpu = torch.device("cpu")
    adjacency = gris.gcn_normalized_adjacency(
        torch.stack([graph["src"], graph["dst"]]), graph["weight"],
        len(embeddings), device=cpu)
    x = torch.from_numpy(embeddings)
    with torch.no_grad():
        fused = gris.appnp_propagate(x, adjacency, GRAPH_ALPHA, GRAPH_STEPS)
    fused = fused.cpu()
    input_mean = fused.mean(dim=0)
    input_std = fused.std(dim=0, unbiased=False).clamp_min(1e-6)
    if INPUT_STANDARDIZE:
        fused = (fused - input_mean) / input_std
    if not USE_GRAPH:
        fused = torch.from_numpy(embeddings)
    return fused, input_mean, input_std


def main(scale_audit: dict | None = None) -> None:
    global BATCH_SIZE_PER_RANK
    if _single_card_mode():
        rank, world_size, local_rank = 0, 1, 0
        BATCH_SIZE_PER_RANK = SINGLE_CARD_BATCH
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.cuda.set_device(0)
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
    embeddings = maybe_apply_pca(load_embeddings(EMBEDDING_FILE), PCA_DIM, SEED)
    # The graph asset already covers every item; the tokenizer trains on all
    # item content (no user/behaviour split is read here).
    train_ids = np.arange(len(embeddings), dtype=np.int64)

    graph = gris.load_behavior_graph(REPO_ROOT)
    if graph["nodes"] != len(embeddings):
        raise ValueError("behaviour graph nodes do not match the embedding table")

    fused, input_mean, input_std = build_fused_input(embeddings, graph)

    all_embeddings = torch.from_numpy(embeddings)
    train_ids_t = torch.from_numpy(train_ids.astype(np.int64))
    dataset = GraphDataset(fused, train_ids_t)
    sampler = (DistributedSampler(dataset, num_replicas=world_size, rank=rank,
                                  shuffle=True, seed=SEED, drop_last=False)
               if world_size > 1 else None)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE_PER_RANK,
                        shuffle=(sampler is None), sampler=sampler,
                        num_workers=NUM_WORKERS, pin_memory=device.type == "cuda",
                        persistent_workers=False)
    config = _tokenizer_config()
    model = RQVAE(config, in_dim=embeddings.shape[1], distance=DISTANCE).to(device)
    if XAVIER_INIT:
        initialize_weights(model)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank,
                    find_unused_parameters=False)
    optimizer = (torch.optim.Adagrad(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
                 if OPTIMIZER.lower() == "adagrad"
                 else torch.optim.AdamW(model.parameters(), lr=LR,
                                        weight_decay=WEIGHT_DECAY))
    total_steps = max(1, EPOCHS * len(loader))
    warmup_steps = max(0, WARMUP_EPOCHS * len(loader))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if total_steps <= warmup_steps:
            return 1.0
        return max(0.0, float(total_steps - step) / float(total_steps - warmup_steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    raw_module = model.module if isinstance(model, DDP) else model
    steps_per_epoch = max(1, len(loader))
    if rank == 0:
        print(f"[GrIS] items={len(embeddings)} train_items={len(train_ids)} "
              f"edges={graph['undirected_edges']} world={world_size} "
              f"batch={BATCH_SIZE_PER_RANK}", flush=True)
        _record(rank, "train_start", config_sha256=CONFIG.sha256,
                config_path=CONFIG.path, epochs=EPOCHS,
                batch_size_per_rank=BATCH_SIZE_PER_RANK,
                total_batch_size=BATCH_SIZE_PER_RANK * world_size, lr=LR,
                weight_decay=WEIGHT_DECAY, hidden_sizes=list(HIDDEN_SIZES),
                codebook_num=CODEBOOK_NUM, codebook_size=list(CODEBOOK_SIZE),
                codebook_dim=CODEBOOK_DIM, beta=BETA, vq_type=VQ_TYPE,
                ema_decay=EMA_DECAY, sk_epsilon=SK_EPSILON, sk_iters=SK_ITERS,
                pca_dim=PCA_DIM, xavier_init=XAVIER_INIT,
                warmup_epochs=WARMUP_EPOCHS, gradient_clip_norm=GRADIENT_CLIP_NORM,
                optimizer=OPTIMIZER, seed=SEED, num_workers=NUM_WORKERS,
                eval_interval=EVAL_INTERVAL, early_stop="disabled",
                graph_alpha=GRAPH_ALPHA, graph_steps=GRAPH_STEPS,
                graph_tau=GRAPH_TAU, graph_beta=GRAPH_BETA,
                num_anchors=NUM_ANCHORS, use_graph=USE_GRAPH,
                graph_nodes=graph["nodes"], graph_edges=graph["undirected_edges"],
                graph_directed_edges=graph["directed_edges"],
                graph_total_weight=graph["total_weight"],
                input_standardize=INPUT_STANDARDIZE,
                input_mean_abs=float(input_mean.abs().mean()),
                input_std_mean=float(input_std.mean()),
                steps_per_epoch=steps_per_epoch, total_steps=total_steps,
                warmup_steps=warmup_steps, per_batch_optimizer_step=True,
                scheduler="LambdaLR(warmup+linear)", loss_terms=["reconstruction",
                                                                  "quantization", "graph"])

    with torch.no_grad():
        raw_module.init_codebook(fused.to(device))
    if world_size > 1:
        dist.barrier()

    final_collision = float("inf")
    final_raw_unique = 0
    global_step = 0
    for epoch in range(1, EPOCHS + 1):
        if sampler is not None:
            sampler.set_epoch(epoch - 1)
        if REFIT_INTERVAL > 0 and epoch > 1 and epoch % REFIT_INTERVAL == 0:
            raw_module.refit_codebooks(fused.to(device), seed=SEED + epoch)
            if rank == 0:
                print("[GrIS] refit codebooks at epoch %d" % epoch, flush=True)
        epoch_t0 = time.time()
        stats = train_epoch(model, loader, device, optimizer, scheduler, graph,
                            step0=global_step, total_steps=total_steps,
                            grad_clip=GRADIENT_CLIP_NORM, graph_beta=GRAPH_BETA,
                            audit=scale_audit if epoch == 1 else None)
        global_step += int(stats["steps"])
        epoch_time_s = round(time.time() - epoch_t0, 3)
        local_loss = torch.tensor(float(stats["loss"]), device=device)
        local_recon = torch.tensor(float(stats["reconstruction"]), device=device)
        local_quant = torch.tensor(float(stats["quantization"]), device=device)
        local_graph = torch.tensor(float(stats["graph"]), device=device)
        if world_size > 1:
            for value in (local_loss, local_recon, local_quant, local_graph):
                dist.all_reduce(value, op=dist.ReduceOp.SUM)
        divisor = max(world_size, 1)
        avg_loss = float(local_loss.item()) / divisor
        avg_recon = float(local_recon.item()) / divisor
        avg_quant = float(local_quant.item()) / divisor
        avg_graph = float(local_graph.item()) / divisor
        cur_lr = optimizer.param_groups[0]["lr"]

        if epoch % EVAL_INTERVAL != 0 and epoch != EPOCHS:
            if rank == 0:
                print(f"[RQ-VAE] epoch={epoch} loss={avg_loss:.6f} recon={avg_recon:.6f} "
                      f"quant={avg_quant:.2e} graph={avg_graph:.4f} lr={cur_lr:.2e} "
                      f"time={epoch_time_s}s", flush=True)
                _record(rank, "train", epoch=epoch, loss=avg_loss, recon=avg_recon,
                        quant=avg_quant, graph=avg_graph, lr=cur_lr,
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
            print(f"[RQ-VAE] epoch={epoch} loss={avg_loss:.6f} unique={unique}/{len(tokens)} "
                  f"collision={final_collision:.6f} time={epoch_time_s}s", flush=True)
            _record(rank, "train", epoch=epoch, loss=avg_loss, recon=avg_recon,
                    quant=avg_quant, graph=avg_graph, lr=cur_lr,
                    epoch_time_s=epoch_time_s,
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
        torch.save(fused.cpu(), RESULT_DIR / "fused_features.pt")
        torch.save({"state_dict": final_state, "epoch": EPOCHS,
                    "collision": final_collision, "selection": "final_epoch",
                    "mechanism": "gris_rq_gae",
                    "input_standardize": INPUT_STANDARDIZE,
                    "input_mean": input_mean.tolist(), "input_std": input_std.tolist(),
                    "graph": {"alpha": GRAPH_ALPHA, "steps": GRAPH_STEPS,
                              "tau": GRAPH_TAU, "beta": GRAPH_BETA,
                              "num_anchors": NUM_ANCHORS}},
                   CHECKPOINT)
        _record(rank, "ckpt_saved", epoch=EPOCHS, path=str(CHECKPOINT),
                reason="final_epoch", collision=final_collision,
                raw_unique=final_raw_unique)
        raw_module.eval()
        with torch.no_grad():
            tokens = raw_module.get_indices(all_embeddings.to(device)).cpu().numpy().astype(np.int64)
        sid = _extend_collisions(tokens, list(CODEBOOK_SIZE))
        if len(np.unique(sid, axis=0)) != len(sid):
            raise RuntimeError("SID extension failed to make item codes unique")
        OUTPUT_SID.parent.mkdir(parents=True, exist_ok=True)
        np.save(OUTPUT_SID, sid)
        payload = {str(item_id): [int(value) for value in row]
                   for item_id, row in enumerate(sid)}
        OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[GrIS] exported raw_shape={tokens.shape} sid_shape={sid.shape} "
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
