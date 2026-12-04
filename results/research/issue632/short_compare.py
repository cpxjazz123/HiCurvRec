"""Issue #632 short control: #630 plain reconstruction vs #632 single rotation.

Same weights, batch, optimiser and seed; isolate the reconstruction path by
running the plain decoder(quantized) forward and the single RotationSTE(e, Q)
forward from one identical model state, then compare the first parameter update
and the first-epoch per-level occupancy.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

TREE = Path("stage2_RQ-VAE/reproduce/TIGER_2018_rot2_rq")
sys.path.insert(0, str(TREE))
sys.path.insert(0, str(TREE.parents[2]))
from model.model import RQVAE
from model.rot import RotationSTE
from losses import build_loss, reconstruction_loss
from train_config import load_train_config
import train_rqvae as entry

torch.manual_seed(42)
torch.cuda.manual_seed_all(42)


def batch():
    import pandas as pd
    train = pd.read_parquet(Path("results/stage0_build_parquet_2018/train.parquet"))
    emb = np.load("stage1_GeneEmbedding/output_2018/sentence_t5.npy")
    item_ids = json.loads(Path("stage1_GeneEmbedding/output_2018/item_ids.json").read_text())
    index = {str(k): i for i, k in enumerate(item_ids)}
    item_col = "item_id" if "item_id" in train.columns else train.columns[-1]
    rows = train[item_col].astype(str).map(index).dropna().astype(int).to_numpy()[:64]
    return torch.from_numpy(emb[rows]).float()


def run(forward_mode):
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    config = load_train_config(TREE / "config/train_config.json")
    model = RQVAE(entry._tokenizer_config(), in_dim=768)
    loss_fn = build_loss(config)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = batch()
    model.train()
    encoded = model.encoder(x)
    quantized, parts, _, tokens = model.rq(encoded)
    if forward_mode == "plain":
        recon = model.decoder(quantized)
    else:
        recon = model.decoder(RotationSTE.apply(encoded, quantized.detach()))
    rec = reconstruction_loss(recon, x)
    total, _ = loss_fn(recon, x, parts)
    opt.zero_grad()
    total.backward()
    enc_grad = model.encoder.mlp[1].weight.grad.clone()
    opt.step()
    after = model.rq(model.encoder(x))[3]
    occ = [int(len(set(after[:, i].tolist()))) for i in range(after.shape[1])]
    return {
        "recon": float(rec.item()),
        "total": float(total.item()),
        "enc_grad_norm": float(enc_grad.norm()),
        "first_update_codes": occ,
        "tokens_equal_to_plain": None,
        "tokens": after.cpu(),
    }


plain = run("plain")
rot = run("rot")
print("plain:", {k: v for k, v in plain.items() if k != "tokens"})
print("rot:  ", {k: v for k, v in rot.items() if k != "tokens"})
print("same codes:", bool(torch.equal(plain["tokens"], rot["tokens"])))
print("enc_grad_ratio:", rot["enc_grad_norm"] / max(plain["enc_grad_norm"], 1e-12))
