"""TIGER_2018_resid_rq: ReSID GAOQ tokenizer (Issue #842).

The mechanism is the paper's offline GAOQ: balanced K-Means, QR-orthogonal
global anchors and Hungarian index matching.  It is not a gradient method; the
frozen ``sentence_t5.npy`` item content is the GAOQ input (the paper's FAMAE
multi-field encoder is not reproducible on Amazon-2018).  One deterministic fit
produces the SID; the epoch loop only re-records that fitted state so the
framework's frozen budget and metrics surface stay intact.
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
import torch

import resid

ARM_NAME = "TIGER_2018_resid_rq"
ARM_VARIANT = "ReSID-GAOQ"


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "stage2_RQ-VAE").is_dir() and (parent / "results").is_dir():
            return parent
    raise FileNotFoundError("repository root above this tree not found")


REPO_ROOT = _repo_root()
RESULT_DIR = REPO_ROOT / "results" / "stage2_RQ-VAE" / ARM_NAME
EMBEDDING_FILE = REPO_ROOT / "stage1_GeneEmbedding" / "output_2018" / "sentence_t5.npy"
TRAIN_FILE = REPO_ROOT / "results" / "stage0_build_parquet_2018" / "train.parquet"
OUTPUT_SID = RESULT_DIR / "sids_for_hgrec.npy"
OUTPUT_JSON = RESULT_DIR / "item_sids.json"
CHECKPOINT = RESULT_DIR / "rqvae_best.pth"
LOG_DIR = REPO_ROOT / "stage2_RQ-VAE" / ARM_NAME / "logs"
METRICS_PATH = LOG_DIR / "training_metrics.jsonl"

EPOCHS = 1000
B1 = resid.B1
B2 = resid.B2
G2 = resid.G2
L2NORM = resid.L2NORM
USE_BALANCED_KMEANS = resid.USE_BALANCED_KMEANS
CODEBOOK_NUM = 3
CODEBOOK_SIZE = (256, 256, 256)
SEED = 42
EVAL_INTERVAL = 50


def _record(rank: int, event: str, **fields) -> None:
    if rank != 0:
        return
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _metrics_lock:
        with METRICS_PATH.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"event": event, "timestamp": time.time(), **fields},
                                    ensure_ascii=False, default=str) + "\n")


_metrics_lock = threading.Lock()
_T0 = time.time()


def _tokenizer_config() -> SimpleNamespace:
    return SimpleNamespace(
        codebook_num=CODEBOOK_NUM,
        codebook_size=CODEBOOK_SIZE,
        codebook_dim=32,
        hidden_sizes=(512, 256, 128),
    )


def _extend_collisions(tokens: np.ndarray, codebook_sizes: list[int]) -> np.ndarray:
    """The project's fixed fourth counter column (RecBole extend path)."""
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


def save_gaoq_export(fit: dict, checkpoint: Path, output_sid: Path,
                     output_json: Path, epoch: int) -> dict:
    """Save the fitted centers and export the three-code SID (+ counter)."""
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    state = resid.state_dict_from_fit(fit)
    diagnostics = resid.diagnostics(fit)
    final_collision = resid.collision(fit["tokens"])
    torch.save({
        "state_dict": state,
        "epoch": epoch,
        "collision": final_collision,
        "selection": "final_epoch",
        "diagnostics": diagnostics,
        "mechanism": "resid_gaoq",
        "b1": fit["b1"], "b2": fit["b2"], "g2": fit["g2"], "b3": fit["b3"],
    }, checkpoint)
    sid = _extend_collisions(fit["tokens"], list(CODEBOOK_SIZE))
    if len(np.unique(sid[:, :3], axis=0)) != len(sid):
        # GAOQ assigns distinct Level-3 anchors inside each bucket; a collision
        # here means the fit state itself is corrupt, not a tail bucket.
        raise RuntimeError("GAOQ produced duplicate three-level codes")
    output_sid.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_sid, sid)
    payload = {str(item_id): [int(value) for value in row]
               for item_id, row in enumerate(sid)}
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {
        "final_collision": final_collision,
        "diagnostics": diagnostics,
        "sid_shape": list(sid.shape),
        "unique_after_extend": int(len(np.unique(sid, axis=0))),
    }


def main() -> None:
    rank = int(os.environ.get("RANK", 0)) if "RANK" in os.environ else 0
    world_size = int(os.environ.get("WORLD_SIZE", 1)) if "WORLD_SIZE" in os.environ else 1
    if rank == 0:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        METRICS_PATH.write_text("", encoding="utf-8")
        print(f"[ReSID GAOQ] offline tokenizer on {EMBEDDING_FILE}", flush=True)

    embeddings = np.load(EMBEDDING_FILE).astype(np.float64)
    _record(rank, "train_start", epochs=EPOCHS, batch_size_per_rank=None,
            total_batch_size=None, lr=None, optimizer=None, seed=SEED,
            world_size=world_size, mechanism="resid_gaoq",
            b1=B1, b2=B2, g2=G2, l2norm=L2NORM,
            use_balancedkmeans=USE_BALANCED_KMEANS,
            per_batch_optimizer_step=False, steps_per_epoch=1,
            items=int(embeddings.shape[0]), embedding_shape=list(embeddings.shape),
            input_path=str(EMBEDDING_FILE.relative_to(REPO_ROOT)),
            fit_data="all item content vectors; no interaction split is read")

    fit = None
    if rank == 0:
        _fit_t0 = time.time()
        fit = resid.fit_gaoq(embeddings, b1=B1, b2=B2, g2=G2, l2norm=L2NORM,
                             use_balanced=USE_BALANCED_KMEANS)
        _record(rank, "gaoq_fit", wall_time_s=round(time.time() - _fit_t0, 3),
                b1=B1, b2=B2, g2=G2, b3=fit["b3"],
                collision=resid.collision(fit["tokens"]),
                distortion=resid.distortion(fit),
                diagnostics=resid.diagnostics(fit))
        print(f"[ReSID GAOQ] fit done in {time.time() - _fit_t0:.1f}s; "
              f"collision={resid.collision(fit['tokens']):.6f}", flush=True)

    final_collision = 0.0
    diagnostics = {}
    for epoch in range(1, EPOCHS + 1):
        loss = resid.distortion(fit) if rank == 0 else 0.0
        if epoch % EVAL_INTERVAL != 0 and epoch != EPOCHS:
            _record(rank, "train", epoch=epoch, loss=loss, recon=loss,
                    collision=None, note="offline fit; epoch re-records the fitted state")
            continue
        if rank == 0:
            final_collision = resid.collision(fit["tokens"])
            diagnostics = resid.diagnostics(fit)
            _record(rank, "train", epoch=epoch, loss=loss, recon=loss,
                    collision=final_collision,
                    raw_unique=int(round((1.0 - final_collision) * len(fit["tokens"]))),
                    raw_total=int(len(fit["tokens"])), dynamics=diagnostics,
                    note="offline fit; epoch re-records the fitted state")
            print(f"[ReSID GAOQ] epoch={epoch} loss={loss:.6f} "
                  f"collision={final_collision:.6f}", flush=True)

    if rank == 0:
        export = save_gaoq_export(fit, CHECKPOINT, OUTPUT_SID, OUTPUT_JSON, EPOCHS)
        _record(rank, "ckpt_saved", epoch=EPOCHS, path=str(CHECKPOINT),
                reason="final_epoch", collision=export["final_collision"],
                raw_unique=int(round((1.0 - export["final_collision"])
                                     * len(fit["tokens"]))))
        _record(rank, "train_end", total_wall_time_s=round(time.time() - _T0, 3),
                final_collision=export["final_collision"],
                checkpoint_selection="final_epoch", sid_shape=export["sid_shape"],
                output_sid=str(OUTPUT_SID), output_json=str(OUTPUT_JSON),
                unique_after_extend=export["unique_after_extend"],
                diagnostics=export["diagnostics"])
        print(f"[ReSID GAOQ] exported {export['sid_shape']} -> {OUTPUT_SID}", flush=True)


def _launch_via_torchrun() -> None:
    """The framework's launcher owns the process group; direct calls run once."""
    if int(os.environ.get("RANK", -1)) >= 0:
        return


if __name__ == "__main__":
    _launch_via_torchrun()
    main()
