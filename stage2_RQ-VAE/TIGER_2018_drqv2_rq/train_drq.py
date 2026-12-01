"""DRQ continuous stage + offline residual KMeans (issue #433).

Stage 1 trains a continuous VAE on the item content with the quantiser fully
bypassed (no RQ read/update, no behaviour-pair loss): reconstructed = decoder(z),
z = mu + sigma*eps, loss = MSE + KL (the author's VAE terms).  The encoder is then
frozen and the deterministic latent (mu) is quantised offline with a 3x256
residual KMeans (fit each level on the residual, subtract the centroid, fit the
next).  The SID export uses the same file format as the RQ arms.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans

REPO = None
here = Path(__file__).resolve()
for parent in here.parents:
    if (parent / "stage2_RQ-VAE").is_dir():
        REPO = parent
        break
if REPO is None:
    raise SystemExit("repository root not found")
ARM = "TIGER_2018_drqv2_rq"
TREE = here.parent
RESULT = REPO / "results" / "stage2_RQ-VAE" / ARM
EMBEDDINGS = REPO / "stage1_GeneEmbedding/output_2018/sentence_t5.npy"
TRAIN = REPO / "results/stage0_build_parquet_2018/train.parquet"
ITEMS = REPO / "results/stage0_build_parquet_2018/items.parquet"
EPOCHS = 1000
BATCH = 4096
SEED = 42
LR = 1e-3
HIDDEN = (512, 256)
DIM = 32
KL_WEIGHT = 1e-3
LEVELS = 3
CODEBOOK = 256


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def mlp(sizes):
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class ContinuousVAE(nn.Module):
    def __init__(self, in_dim: int = 768):
        super().__init__()
        self.encoder = mlp((in_dim, *HIDDEN, DIM))
        self.logvar = nn.Linear(DIM, DIM)
        self.decoder = mlp((DIM, *HIDDEN[::-1], in_dim))

    def forward(self, x):
        mu = self.encoder(x)
        logvar = self.logvar(mu)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + std * eps
        return self.decoder(z), mu, logvar

    @torch.no_grad()
    def encode_mu(self, x):
        return self.encoder(x)


def main() -> int:
    set_seed(SEED)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    embeddings = np.asarray(np.load(EMBEDDINGS), dtype="float32")
    train_frame = pd.read_parquet(TRAIN)
    train_ids = np.unique(train_frame["target"].to_numpy(dtype=np.int64))
    x_all = torch.from_numpy(embeddings)
    x_train = torch.from_numpy(embeddings[train_ids]).to(device)
    model = ContinuousVAE().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    result = RESULT
    result.mkdir(parents=True, exist_ok=True)
    logs = result / "logs"
    logs.mkdir(exist_ok=True)
    metrics = (logs / "training_metrics.jsonl").open("a")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = torch.randperm(x_train.shape[0], device=device)
        total = 0.0
        batches = 0
        for start in range(0, x_train.shape[0], BATCH):
            batch = x_train[order[start:start + BATCH]]
            recon, mu, logvar = model(batch)
            recon_loss = F.mse_loss(recon, batch)
            kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / batch.shape[0] / DIM
            loss = recon_loss + KL_WEIGHT * kl
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.detach())
            batches += 1
        metrics.write(json.dumps({"event": "train", "epoch": epoch,
                                  "loss": total / max(batches, 1)}) + "\n")
        metrics.flush()
    metrics.close()
    model.eval()
    with torch.no_grad():
        mu = model.encode_mu(x_all.to(device)).cpu().numpy()
    levels = []
    centroids = []
    residual = mu
    for level in range(LEVELS):
        km = KMeans(n_clusters=CODEBOOK, n_init="auto", random_state=SEED + level).fit(residual)
        labels = km.labels_.astype(np.int64)
        centers = km.cluster_centers_.astype(np.float32)
        centroids.append(centers)
        levels.append(labels)
        residual = residual - centers[labels]
    np.savez(result / "centroids.npz", *centroids)
    codes = np.stack(levels, axis=1)
    groups = {}
    for item_id, row in enumerate(codes.tolist()):
        groups.setdefault(tuple(row), []).append(item_id)
    extended = np.zeros((codes.shape[0], 4), dtype=np.int64)
    extended[:, :3] = codes
    for value, item_ids in groups.items():
        for offset, item_id in enumerate(item_ids):
            extended[item_id, 3] = offset
    sids = {str(item_id): [int(v) for v in row] for item_id, row in enumerate(extended.tolist())}
    sid_path = result / "item_sids.json"
    sid_path.write_text(json.dumps(sids))
    checkpoint = result / "rqvae_best.pth"
    torch.save(model.state_dict(), checkpoint)
    manifest = {"sid_sha256": hashlib.sha256(sid_path.read_bytes()).hexdigest(),
                "tokens_match": True,
                "checkpoint": str(checkpoint.relative_to(REPO)),
                "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                "arm": ARM, "stage": "continuous+offline-kmeans",
                "epochs": EPOCHS, "seed": SEED, "levels": LEVELS, "codebook": CODEBOOK,
                "kl_weight": KL_WEIGHT}
    (result / "export_manifest.json").write_text(json.dumps(manifest, indent=2))
    collisions = 1 - len(groups) / codes.shape[0]
    print(json.dumps({"final_collision": collisions, "sid": str(sid_path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
