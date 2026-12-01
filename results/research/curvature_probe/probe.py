"""Zero-training counterfactual: curvature-temperature Sinkhorn on frozen GraphCoord."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq"))
sys.path.insert(0, str(REPO / "stage2_RQ-VAE/TIGER_2018_graphcurv_rq"))
from model.model import RQVAE  # noqa: E402
import train_rqvae as T  # noqa: E402
from curvature import CurvatureTarget  # noqa: E402

RUN = REPO / "results/stage2_RQ-VAE/_runs/stage2_397339a04d674235a5abc8bdffe3caaa/TIGER_2018_graphcoord_rq/result"
OUT = REPO / "results/research/curvature_probe"
CHECKPOINT = RUN / "rqvae_best.pth"
BASELINE_SID = RUN / "item_sids.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def config():
    sizes = list(T.CODEBOOK_SIZE)
    return SimpleNamespace(hidden_sizes=T.HIDDEN_SIZES, codebook_num=T.CODEBOOK_NUM,
                           codebook_size=tuple(sizes), codebook_dim=T.CODEBOOK_DIM,
                           dropout=0.0, beta=T.BETA, vq_type=T.VQ_TYPE,
                           ema_decay=T.EMA_DECAY, fix_code_embs=False,
                           sk_epsilon=T.SK_EPSILON, sk_iters=T.SK_ITERS)


def sinkhorn_temperature(centered, epsilon_rows, iterations):
    logq = -centered / epsilon_rows[:, None]
    b, k = logq.shape
    logq = logq - torch.logsumexp(logq, dim=(0, 1), keepdim=True)
    for _ in range(iterations):
        logq = logq - torch.logsumexp(logq, dim=0, keepdim=True) - torch.log(torch.tensor(k, dtype=logq.dtype, device=logq.device))
        logq = logq - torch.logsumexp(logq, dim=1, keepdim=True) - torch.log(torch.tensor(b, dtype=logq.dtype, device=logq.device))
    return logq + torch.log(torch.tensor(b, dtype=logq.dtype, device=logq.device))


def main():
    torch.manual_seed(T.SEED)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    embeddings = T.load_embeddings(T.EMBEDDING_FILE)
    x = torch.from_numpy(embeddings).to(device)
    model = RQVAE(config(), in_dim=embeddings.shape[1]).to(device)
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    model.load_state_dict(state["state_dict"])
    model.eval()
    curv = CurvatureTarget()
    c = torch.from_numpy(curv.features[:, 0]).to(device)
    with torch.no_grad():
        latent = model.encoder(x)
        tokens = torch.empty((latent.shape[0], 3), dtype=torch.long, device=device)
        residual = latent
        margins = []
        for level in range(3):
            layer = model.rq.vq_layers[level]
            distances = layer._distances(residual)
            if level < 2:
                idx = distances.argmin(dim=-1)
                top2 = distances.topk(2, largest=False).values
                margins.append((top2[:, 1] - top2[:, 0]).cpu().numpy())
            else:
                centered = layer.center_distance(distances).double()
                epsilon = T.SK_EPSILON * torch.exp(torch.tanh(c).double())
                q = sinkhorn_temperature(centered, epsilon, T.SK_ITERS)
                if not torch.isfinite(q).all(): raise RuntimeError("non-finite logq")
                idx = q.argmax(dim=-1)
                margins.append((torch.sort(q, dim=-1, descending=True).values[:, 0]
                                - torch.sort(q, dim=-1, descending=True).values[:, 1]).cpu().numpy())
            tokens[:, level] = idx
            quant = layer.embed_code(idx)
            residual = residual - quant
    tokens_np = tokens.cpu().numpy()
    extended = T._extend_collisions(tokens_np, list(T.CODEBOOK_SIZE))
    baseline = json.loads(BASELINE_SID.read_text(encoding="utf-8"))
    base = np.asarray([baseline[str(i)] for i in range(len(tokens_np))], dtype=np.int64)
    triples = {tuple(int(v) for v in row[:3]) for row in extended.tolist()}
    base_triples = {tuple(int(v) for v in row[:3]) for row in base.tolist()}
    changed_l3 = int((extended[:, 2] != base[:, 2]).sum())
    changed_all = int((extended[:, :3] != base[:, :3]).any(axis=1).sum())
    collision = 1.0 - len(triples) / len(tokens_np)
    metadata = {
        "schema": "genrec.curvature_probe/1",
        "checkpoint": str(CHECKPOINT), "checkpoint_sha256": sha256(CHECKPOINT),
        "baseline_sid": str(BASELINE_SID), "baseline_sid_sha256": sha256(BASELINE_SID),
        "curvature_target_sha256": curv.digest,
        "epsilon_base": T.SK_EPSILON, "beta": 1.0, "iterations": T.SK_ITERS,
        "rows": int(len(tokens_np)), "changed_l3": changed_l3,
        "changed_any_level": changed_all,
        "baseline_unique_triples": len(base_triples),
        "probe_unique_triples": len(triples),
        "baseline_collision": 1.0 - len(base_triples) / len(tokens_np),
        "probe_collision": collision,
        "l1_margin_mean": float(np.mean(margins[0])),
        "l2_margin_mean": float(np.mean(margins[1])),
        "l3_confidence_margin_mean": float(np.mean(margins[2])),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "tokens.npy", extended)
    (OUT / "item_sids.json").write_text(json.dumps({str(i): row.tolist() for i, row in enumerate(extended)}), encoding="utf-8")
    (OUT / "probe_metrics.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
