"""Issue #632 diagnostic: per-epoch per-level occupancy, chain vs single rotation.

The two 1000-epoch formal runs only log cumulative uniqueness at export, so this
short diagnostic mirrors the trainer (same data order, init, optimiser and
1000-epoch LR schedule) for 300 epochs and records the trajectory of the level
occupancies plus the e->Q rotation geometry to locate the collapse onset.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

TREE = Path("stage2_RQ-VAE/reproduce/TIGER_2018_rot2_rq")
sys.path.insert(0, str(TREE))
from model.model import RQVAE
from model.rot import RotationSTE
from losses import build_loss
from train_config import load_train_config
import train_rqvae as entry

torch.manual_seed(entry.SEED)
emb = np.load("stage1_GeneEmbedding/output_2018/sentence_t5.npy")
ids = np.unique(pd.read_parquet("results/stage0_build_parquet_2018/train.parquet")["target"].to_numpy(np.int64))
train = torch.from_numpy(emb)[torch.from_numpy(ids)]
loader = DataLoader(TensorDataset(train), batch_size=entry.BATCH_SIZE_PER_RANK, shuffle=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

config = load_train_config(TREE / "config/train_config.json")
base = RQVAE(entry._tokenizer_config(), in_dim=emb.shape[1]).to(device)
entry.initialize_tiger_weights(base)
with torch.no_grad():
    base.init_codebook(train.to(device))
criterion = build_loss(config)


def geometry(model, batch):
    with torch.no_grad():
        e = model.encoder(batch)
        q, _, _, _ = model.rq(e)
        ne = e.norm(dim=-1, keepdim=True)
        nq = q.norm(dim=-1, keepdim=True)
        u = e / ne.clamp_min(1e-8)
        qn = q / nq.clamp_min(1e-8)
        cos = (u * qn).sum(-1)
        sin = (qn - cos[:, None] * u).norm(dim=-1)
        return float(cos.mean()), float(sin.mean()), float((nq / ne.clamp_min(1e-8)).mean())


def run(mode):
    model = copy.deepcopy(base)
    opt = torch.optim.AdamW(model.parameters(), lr=entry.LR, weight_decay=entry.WEIGHT_DECAY)
    total_steps = 1000 * len(loader)
    warmup_steps = entry.WARMUP_EPOCHS * len(loader)

    def lr_lambda(step):
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        return max(0.0, float(total_steps - step) / float(total_steps - warmup_steps))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rows = []
    for epoch in range(1, 301):
        model.train()
        opt.zero_grad(set_to_none=True)
        n_chunks = len(loader)
        acc = 0.0
        recon_acc = 0.0
        for (batch,) in loader:
            batch = batch.to(device)
            e = model.encoder(batch)
            q, parts, _, _ = model.rq(e)
            if mode == "chain":
                recon = model.decoder(q)
            elif mode == "hybrid":
                single = RotationSTE.apply(e, q.detach())
                recon = model.decoder(single + (q - q.detach()))
            elif mode == "hybrid_scaled":
                single = RotationSTE.apply(e, q.detach())
                recon = model.decoder(single + (q - q.detach()))
            else:
                recon = model.decoder(RotationSTE.apply(e, q.detach()))
            loss, comps = criterion(recon, batch, parts)
            (loss / n_chunks).backward()
            acc += float(loss.detach())
            recon_acc += float(comps["reconstruction"].detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), entry.GRADIENT_CLIP_NORM)
        opt.step()
        sched.step()
        if epoch % 25 == 0 or epoch <= 5:
            model.eval()
            with torch.no_grad():
                tokens = model.get_indices(train[:8096].to(device))
                occ = [len(set(tokens[:, i].tolist())) for i in range(tokens.shape[1])]
                cos, sin, ratio = geometry(model, train[:4096].to(device))
            rows.append({"epoch": epoch, "mode": mode, "loss": round(acc, 6),
                         "recon": round(recon_acc, 6), "levels": occ,
                         "cos": round(cos, 4), "sin": round(sin, 4), "qr": round(ratio, 4)})
            print(rows[-1], flush=True)
    return rows


all_rows = run("chain") + run("hybrid_scaled")
out = Path("results/research/issue632/trajectory.json")
out.write_text(json.dumps(all_rows, indent=2))
print("wrote", out)
