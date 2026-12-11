"""Train the LAMIA palette (Issue #982; diagnostics only)."""
from __future__ import annotations
import json, math, os, random, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import RQVAE
from train_config import load_train_config

def _root():
    here = Path(__file__).resolve()
    for parent in here.parents:
        if all((parent / m).is_dir() for m in ("stage2_RQ-VAE", "results", "stage1_GeneEmbedding")):
            return parent
    raise RuntimeError("no repository root")

REPO_ROOT = _root()
ARM_NAME = "TIGER_2018_lamia_rq"
RESULT_DIR = REPO_ROOT / "results" / "stage2_RQ-VAE" / ARM_NAME
EMBEDDING_FILE = REPO_ROOT / "stage1_GeneEmbedding" / "output_2018" / "sentence_t5.npy"
COLLAB_FILE = REPO_ROOT / "reprodce_data" / "code" / "LETTER" / "RQ-VAE" / "ckpt" / "Instruments-32d-sasrec.pt"
OUTPUT_JSON = RESULT_DIR / "item_sids.json"
OUTPUT_SID = RESULT_DIR / "sids_for_hgrec.npy"
CHECKPOINT = RESULT_DIR / "rqvae_best.pth"
LOG_DIR = REPO_ROOT / "stage2_RQ-VAE" / ARM_NAME / "logs"
METRICS_PATH = LOG_DIR / "training_metrics.jsonl"
CONFIG_FILE = Path(__file__).resolve().with_name("config") / "train_config.json"
CONFIG = load_train_config(CONFIG_FILE)
EPOCHS = CONFIG.EPOCHS
BATCH = CONFIG.BATCH_SIZE_PER_RANK
LR = CONFIG.LR
WEIGHT_DECAY = CONFIG.WEIGHT_DECAY
SEED = CONFIG.SEED
GRAD_CLIP = CONFIG.GRADIENT_CLIP_NORM
EVAL_INTERVAL = CONFIG.EVAL_INTERVAL
_metrics_truncated = False
_T0 = time.time()

def _record(event, **fields):
    global _metrics_truncated
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    rec = {"event": event, "timestamp": time.time(), "wall_time_s": round(time.time() - _T0, 3)}
    rec.update(fields)
    if not _metrics_truncated:
        METRICS_PATH.write_text("", encoding="utf-8"); _metrics_truncated = True
    with METRICS_PATH.open("a", encoding="utf-8") as h:
        h.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n"); h.flush()

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

def load_embeddings(path=EMBEDDING_FILE):
    data = np.asarray(np.load(path), dtype="float32")
    if data.ndim != 2 or not np.isfinite(data).all(): raise ValueError("bad embeddings")
    return data

def _config():
    return SimpleNamespace(palette_heads=CONFIG.PALETTE_HEADS, palette_dim=CONFIG.PALETTE_DIM,
                           kmeans_k=CONFIG.KMEANS_K, contrastive_weight=CONFIG.CONTRASTIVE_WEIGHT,
                           lambda_code=CONFIG.LAMBDA_CODE, soft_temperature=CONFIG.SOFT_TEMPERATURE,
                           orthogonal_seed=CONFIG.ORTHOGONAL_SEED)

def load_collaborative(path=COLLAB_FILE):
    data = torch.load(path, map_location="cpu", weights_only=False)
    return data.detach().float().numpy()

def _grad_norm(loss, params):
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return math.sqrt(sum(float(g.detach().pow(2).sum()) for g in grads if g is not None))

def _palette_correlation(parts):
    vals = []
    for i in range(min(2, len(parts))):
        for j in range(i + 1, min(2, len(parts))):
            a = F.normalize(parts[i], dim=-1); b = F.normalize(parts[j], dim=-1)
            vals.append(float((a * b).sum(-1).abs().mean()))
    return float(np.mean(vals))

def _extend(tokens):
    # Three parallel codes are the LAMIA SID; no residual counter exists.
    return tokens

def main(scale_audit=None):
    set_seed(SEED)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    embeddings_np = load_embeddings(); collab_np = load_collaborative()
    embeddings = torch.from_numpy(embeddings_np).to(device)
    collaborative = torch.from_numpy(collab_np).to(device)
    model = RQVAE(_config(), in_dim=embeddings.shape[1], col_dim=collab_np.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = max(1, math.ceil(len(embeddings) / BATCH)); total_steps = EPOCHS * steps_per_epoch
    warmup = min(total_steps, max(50, int(0.1 * total_steps)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1.0, (step + 1) / warmup) * max(0.2, 1 - 0.8 * step / max(1, total_steps)))
    model.fit_kmeans(embeddings, collaborative, SEED)
    _record("train_start", config_sha256=CONFIG.sha256, config_path=CONFIG.path, epochs=EPOCHS,
            batch_size_per_rank=BATCH, world_size=1, total_batch_size=BATCH, lr=LR,
            weight_decay=WEIGHT_DECAY, optimizer="AdamW", scheduler="LambdaLR(warmup50+linear0.2)",
            per_batch_optimizer_step=True, steps_per_epoch=steps_per_epoch, total_steps=total_steps,
            seed=SEED, palette_heads=CONFIG.PALETTE_HEADS, palette_dim=CONFIG.PALETTE_DIM,
            kmeans_k=CONFIG.KMEANS_K, contrastive_weight=CONFIG.CONTRASTIVE_WEIGHT,
            lambda_code=CONFIG.LAMBDA_CODE, discretisation="independent KMeans per facet, no residual")
    step = 0; final_unique = 0; final_collision = float("inf"); last = {}
    for epoch in range(1, EPOCHS + 1):
        model.train(); order = torch.randperm(len(embeddings), device=device); running = 0.0; t0 = time.time()
        if epoch == 1:
            try:
                from tools.mcp_shared.determinism import core as _detcore
                _detcore.record_first_batch(order[:BATCH])
            except Exception:
                pass
        for start in range(0, len(order), BATCH):
            idx = order[start:start + BATCH]; optimizer.zero_grad(set_to_none=True)
            loss, terms, _ = model.objective(embeddings[idx], collaborative[idx])
            if not torch.isfinite(loss): raise RuntimeError("non-finite LAMIA loss at %d" % step)
            if scale_audit is not None and epoch == 1:
                recon_params = list(model.parameters())
                groups = {"reconstruction": recon_params, "contrastive": recon_params}
                # Same parameters feed both terms; measure each term's own gradient.
                total = _grad_norm(loss, recon_params)
                shares = {"reconstruction": _grad_norm(terms["reconstruction"], recon_params) / total if total else 0.0,
                          "contrastive": _grad_norm(terms["contrastive"], recon_params) / total if total else 0.0,
                          "code_independence": _grad_norm(terms["code_independence"], recon_params) / total if total else 0.0}
                scale_audit.setdefault("batches", []).append({
                    "step": step, "losses": {k: float(v.detach()) for k, v in terms.items()},
                    "grad_norm_share": shares})
            loss.backward()
            if GRAD_CLIP > 0: torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step(); scheduler.step(); running += float(loss.detach())
            last = {k: float(v.detach()) for k, v in terms.items()}; step += 1
        elapsed = round(time.time() - t0, 3); avg = running / steps_per_epoch
        model.eval()
        with torch.no_grad():
            parts = model.palettes(embeddings, collaborative)
            corr = _palette_correlation(parts)
            if epoch == 1:
                model.fit_kmeans(embeddings, collaborative, SEED)
            tokens = model.get_indices(embeddings, collaborative).cpu().numpy().astype(np.int64)
        unique = int(len(np.unique(tokens, axis=0))); collision = 1 - unique / len(tokens)
        final_unique, final_collision = unique, collision
        _record("train", epoch=epoch, loss=avg, **last, lr=optimizer.param_groups[0]["lr"],
                epoch_time_s=elapsed, collision=collision, raw_unique=unique, raw_total=len(tokens),
                palette_correlation=corr, steps=steps_per_epoch)
        if epoch == 1 or epoch % EVAL_INTERVAL == 0 or epoch == EPOCHS:
            print(f"[LAMIA] epoch={epoch}/{EPOCHS} loss={avg:.6f} collision={collision:.6f} corr={corr:.4f}", flush=True)
    # Fit the final KMeans on the training palettes and export on CPU.
    model.cpu().eval(); embeddings_cpu = embeddings.cpu(); collab_cpu = collaborative.cpu()
    with torch.no_grad():
        model.fit_kmeans(embeddings_cpu, collab_cpu, SEED)
        tokens = model.get_indices(embeddings_cpu, collab_cpu).numpy().astype(np.int64)
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "epoch": EPOCHS, "collision": final_collision,
                "selection": "final_epoch", "mechanism": "lamia",
                "lamia": {"palette_heads": CONFIG.PALETTE_HEADS, "kmeans_k": CONFIG.KMEANS_K,
                          "contrastive_weight": CONFIG.CONTRASTIVE_WEIGHT,
                          "discretisation": "independent KMeans per facet, no residual"}}, CHECKPOINT)
    _record("ckpt_saved", epoch=EPOCHS, path=str(CHECKPOINT), reason="final_epoch",
            collision=final_collision, raw_unique=final_unique)
    OUTPUT_SID.parent.mkdir(parents=True, exist_ok=True); np.save(OUTPUT_SID, tokens)
    OUTPUT_JSON.write_text(json.dumps({str(i): [int(v) for v in row] for i, row in enumerate(tokens)}, indent=2), encoding="utf-8")
    _record("train_end", total_wall_time_s=round(time.time() - _T0, 3), final_collision=final_collision,
            checkpoint_selection="final_epoch", sid_shape=list(tokens.shape),
            unique_after_extend=len(np.unique(tokens, axis=0)), output_sid=str(OUTPUT_SID))
    print(f"[LAMIA] exported shape={tokens.shape} unique={len(np.unique(tokens,axis=0))} -> {OUTPUT_SID}", flush=True)

if __name__ == "__main__":
    main()
