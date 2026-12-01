"""Counterfactual: curvature-temperature Sinkhorn on L1, then plain L2/L3."""
from __future__ import annotations
import hashlib, json, sys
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
OUT = REPO / "results/research/curvature_probe/l1"
CHECKPOINT = RUN / "rqvae_best.pth"

def sha256(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def config():
    return SimpleNamespace(hidden_sizes=T.HIDDEN_SIZES, codebook_num=T.CODEBOOK_NUM,
        codebook_size=tuple(T.CODEBOOK_SIZE), codebook_dim=T.CODEBOOK_DIM, dropout=0.0,
        beta=T.BETA, vq_type=T.VQ_TYPE, ema_decay=T.EMA_DECAY, fix_code_embs=False,
        sk_epsilon=T.SK_EPSILON, sk_iters=T.SK_ITERS)

def sinkhorn(centered, epsilon_rows, iterations):
    logq = -centered / epsilon_rows[:, None]
    b, k = logq.shape
    logq = logq - torch.logsumexp(logq, dim=(0, 1), keepdim=True)
    for _ in range(iterations):
        logq = logq - torch.logsumexp(logq, dim=0, keepdim=True) - torch.log(torch.tensor(k, dtype=logq.dtype, device=logq.device))
        logq = logq - torch.logsumexp(logq, dim=1, keepdim=True) - torch.log(torch.tensor(b, dtype=logq.dtype, device=logq.device))
    return logq + torch.log(torch.tensor(b, dtype=logq.dtype, device=logq.device))

def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    emb = T.load_embeddings(T.EMBEDDING_FILE); x = torch.from_numpy(emb).to(device)
    model = RQVAE(config(), in_dim=emb.shape[1]).to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=False)["state_dict"])
    model.eval()
    curv = CurvatureTarget(); c = torch.from_numpy(curv.features[:, 0]).to(device)
    with torch.no_grad():
        latent = model.encoder(x); residual = latent
        tokens = torch.empty((len(latent), 3), dtype=torch.long, device=device)
        l1_confidence = None
        for level, layer in enumerate(model.rq.vq_layers):
            dist = layer._distances(residual)
            if level == 0:
                centered = layer.center_distance(dist).double()
                eps = T.SK_EPSILON * torch.exp(torch.tanh(c).double())
                eps = torch.clamp(eps, min=T.SK_EPSILON * 0.25, max=T.SK_EPSILON)
                q = sinkhorn(centered, eps, T.SK_ITERS)
                if not torch.isfinite(q).all(): raise RuntimeError("non-finite logq")
                idx = q.argmax(-1)
                top = torch.sort(q, dim=-1, descending=True).values
                l1_confidence = (top[:, 0] - top[:, 1]).cpu().numpy()
            else:
                idx = dist.argmin(-1)
            tokens[:, level] = idx
            residual = residual - layer.embed_code(idx)
    t = tokens.cpu().numpy(); ext = T._extend_collisions(t, list(T.CODEBOOK_SIZE))
    base = json.loads((RUN / "item_sids.json").read_text())
    b = np.asarray([base[str(i)] for i in range(len(t))], dtype=np.int64)
    triples = {tuple(map(int, r[:3])) for r in ext.tolist()}
    base_triples = {tuple(map(int, r[:3])) for r in b.tolist()}
    changed_l1 = int((ext[:, 0] != b[:, 0]).sum())
    meta = {
        "schema": "genrec.curvature_probe.l1/1", "checkpoint_sha256": sha256(CHECKPOINT),
        "curvature_target_sha256": curv.digest, "epsilon_base": T.SK_EPSILON,
        "beta": 1.0, "iterations": T.SK_ITERS, "one_sided_clamp": [0.25 * T.SK_EPSILON, T.SK_EPSILON],
        "rows": len(t), "changed_l1": changed_l1,
        "l1_unique": int(len(set(ext[:, 0].tolist()))),
        "baseline_l1_unique": int(len(set(b[:, 0].tolist()))),
        "probe_collision": 1.0 - len(triples) / len(t),
        "baseline_collision": 1.0 - len(base_triples) / len(t),
        "l1_confidence_margin_mean": float(np.mean(l1_confidence)),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "tokens.npy", ext)
    (OUT / "item_sids.json").write_text(json.dumps({str(i): r.tolist() for i, r in enumerate(ext)}))
    (OUT / "probe_metrics.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))

if __name__ == "__main__": main()
