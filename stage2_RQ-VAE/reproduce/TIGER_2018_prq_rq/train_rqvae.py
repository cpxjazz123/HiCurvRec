"""Fit and export the PRQ-KMeans post-hoc tokenizer (Issue #977).

No decoder, no gradient training. ``fit`` learns the global mean and three
codebooks on PCA-32 item embeddings; ``export`` assigns hard SIDs, writes the
checkpoint and the project's item_sids.json.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import prq
from train_config import load_train_config


def _repository_root(start: Path | None = None) -> Path:
    """Locate the repository root by the full marker set.

    The immutable run snapshot lives under ``results/stage2_RQ-VAE/_runs/...``;
    the repository's ``results`` directory itself contains ``results/`` and
    ``stage2_RQ-VAE/``, so two markers would resolve to ``<repo>/results`` and
    point the embedding path at a non-existent file.  Requiring
    ``stage1_GeneEmbedding`` too (the same marker set as the other Stage2
    trees) makes the snapshot resolve to the real root.
    """
    here = Path(start).resolve() if start is not None else Path(__file__).resolve()
    markers = ("stage2_RQ-VAE", "results", "stage1_GeneEmbedding")
    for parent in here.parents:
        if all((parent / marker).is_dir() for marker in markers):
            return parent
    raise RuntimeError("repository root above this tree not found")


REPO_ROOT = _repository_root()
ARM_NAME = "TIGER_2018_prq_rq"
SINGLE_GPU_ENV = "GENREC_SINGLE_GPU"
RESULT_DIR = REPO_ROOT / "results" / "stage2_RQ-VAE" / ARM_NAME
EMBEDDING_FILE = REPO_ROOT / "stage1_GeneEmbedding" / "output_2018" / "sentence_t5.npy"
OUTPUT_SID = RESULT_DIR / "sids_for_hgrec.npy"
OUTPUT_JSON = RESULT_DIR / "item_sids.json"
CHECKPOINT = RESULT_DIR / "rqvae_best.pth"
LOG_DIR = REPO_ROOT / "stage2_RQ-VAE" / ARM_NAME / "logs"
METRICS_PATH = LOG_DIR / "training_metrics.jsonl"

CONFIG_FILE = Path(__file__).resolve().with_name("config") / "train_config.json"
CONFIG = load_train_config(CONFIG_FILE)
EPOCHS = CONFIG.EPOCHS
CODEBOOK_NUM = CONFIG.CODEBOOK_NUM
CODEBOOK_SIZE = tuple(CONFIG.CODEBOOK_SIZE)
CODEBOOK_DIM = CONFIG.CODEBOOK_DIM
TOPK = CONFIG.TOPK
BETA = CONFIG.BETA
ITERATIONS = CONFIG.ITERATIONS
SEED = CONFIG.SEED
EVAL_INTERVAL = CONFIG.EVAL_INTERVAL

_metrics_lock = threading.Lock()
_T0 = time.time()


def _record(rank: int, event: str, **fields) -> None:
    if rank != 0:
        return
    rec = {"event": event, "timestamp": time.time(),
           "wall_time_s": round(time.time() - _T0, 3)}
    rec.update(fields)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _metrics_lock:
        with METRICS_PATH.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            handle.flush()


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
    return SimpleNamespace(codebook_num=CODEBOOK_NUM,
                           codebook_size=CODEBOOK_SIZE,
                           codebook_dim=CODEBOOK_DIM)


def _pca(embeddings: np.ndarray, dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from sklearn.decomposition import PCA
    model = PCA(n_components=dim, random_state=SEED)
    projected = model.fit_transform(embeddings).astype(np.float64)
    return projected, model.mean_.astype(np.float32), model.components_.astype(np.float32)


def fit(embeddings: np.ndarray) -> dict:
    projected, mean, components = _pca(embeddings, CODEBOOK_DIM)
    state = prq.fit_prq(projected, CODEBOOK_SIZE, topk=TOPK, beta=BETA,
                        iterations=ITERATIONS, seed=SEED)
    tokens, residuals, _ = prq.encode_prq(projected, state)
    state.update({"pca_mean": mean, "pca_components": components,
                  "projected": projected, "tokens": tokens,
                  "residuals": residuals})
    return state


def export(state: dict) -> dict:
    tokens = state["tokens"]
    sid = _extend_collisions(tokens, list(CODEBOOK_SIZE))
    if len(np.unique(sid, axis=0)) != len(sid):
        raise RuntimeError("SID extension failed to make item codes unique")
    OUTPUT_SID.parent.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT_SID, sid)
    payload = {str(i): [int(v) for v in row] for i, row in enumerate(sid)}
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"sid": sid, "collision": prq.collision(tokens),
            "diagnostics": prq.diagnostics(tokens, state["codebooks"], state["residuals"])}


def main() -> None:
    import torch
    from model import RQVAE
    rank = int(os.environ.get("RANK", 0)) if "RANK" in os.environ else 0
    embeddings = np.load(EMBEDDING_FILE).astype(np.float64)
    if rank == 0:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        METRICS_PATH.write_text("", encoding="utf-8")
        print(f"[PRQ-KMeans] fitting on {embeddings.shape} embeddings", flush=True)
    _record(rank, "train_start", epochs=EPOCHS, batch_size_per_rank=None,
            total_batch_size=None, lr=None, optimizer=None, seed=SEED,
            mechanism="prq_kmeans", codebook_num=CODEBOOK_NUM,
            codebook_size=list(CODEBOOK_SIZE), codebook_dim=CODEBOOK_DIM,
            topk=TOPK, beta=BETA, iterations=ITERATIONS,
            per_batch_optimizer_step=False, steps_per_epoch=1,
            items=int(embeddings.shape[0]), embedding_shape=list(embeddings.shape),
            input_path=str(EMBEDDING_FILE.relative_to(REPO_ROOT)),
            loss_terms=[],
            note="post-hoc fitting; no gradient objective or decoder")
    state = fit(embeddings) if rank == 0 else None
    if rank == 0:
        diagnostics = prq.diagnostics(state["tokens"], state["codebooks"],
                                      state["residuals"])
        _record(rank, "prq_fit", iteration=ITERATIONS, topk=TOPK, beta=BETA,
                collision=diagnostics["collision"], diagnostics=diagnostics)
        print(f"[PRQ-KMeans] fit collision={diagnostics['collision']:.6f}", flush=True)
    first_collision = diagnostics["collision"] if rank == 0 else 0.0
    for epoch in range(1, EPOCHS + 1):
        if rank == 0:
            _record(rank, "train", epoch=epoch, loss=0.0, recon=0.0,
                    collision=first_collision,
                    raw_unique=int(round((1.0 - first_collision) * len(embeddings))),
                    raw_total=int(len(embeddings)),
                    note="post-hoc fit; epoch re-records the fitted state")
    if rank == 0:
        result = export(state)
        model = RQVAE(_tokenizer_config(), in_dim=int(state["pca_mean"].shape[0]))
        import torch
        model.pca_mean.copy_(torch.from_numpy(state["pca_mean"]))
        model.pca_components.copy_(torch.from_numpy(state["pca_components"]))
        model.mu.copy_(torch.from_numpy(state["mu"]))
        model.codebooks.copy_(torch.from_numpy(np.stack(state["codebooks"])))
        checkpoint = {
            "state_dict": model.state_dict(),
            "epoch": EPOCHS,
            "collision": result["collision"],
            "selection": "final_epoch",
            "mechanism": "prq_kmeans",
            "prq": {"topk": TOPK, "beta": BETA, "iterations": ITERATIONS,
                    "codebook_num": CODEBOOK_NUM,
                    "codebook_size": list(CODEBOOK_SIZE),
                    "codebook_dim": CODEBOOK_DIM,
                    "pca_dim": CODEBOOK_DIM},
        }
        CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, CHECKPOINT)
        _record(rank, "ckpt_saved", epoch=EPOCHS, path=str(CHECKPOINT),
                reason="final_epoch", collision=result["collision"])
        _record(rank, "train_end", total_wall_time_s=round(time.time() - _T0, 3),
                final_collision=result["collision"],
                checkpoint_selection="final_epoch",
                sid_shape=list(result["sid"].shape),
                output_sid=str(OUTPUT_SID), output_json=str(OUTPUT_JSON),
                unique_after_extend=len(np.unique(result["sid"], axis=0)),
                diagnostics=result["diagnostics"])
        print(f"[PRQ-KMeans] exported {result['sid'].shape} -> {OUTPUT_SID}",
              flush=True)


if __name__ == "__main__":
    main()
