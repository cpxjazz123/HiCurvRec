"""Issue #645 round 3 diagnosis: locate the first divergence from #632 and
compare the two reconstruction VJP paths on the same batch.

Owner instruction (comment 2026-12-05T04:53:46Z): keep item order, init,
optimiser and hard codes; find the first epoch where L1/L2 occupancy differs
from the #632 scaled-parallel control; on the same batch measure ||e||,
||Q||/||e||, the norms and angle of the per-level chain VJP and the cumulative
rotation VJP, and the commitment gradient.  Only then change one backprop
connection.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_rot2_rq"
sys.path.insert(0, str(TREE))
from model.model import RQVAE  # noqa: E402
from model.rot import ChainThenRotation, ChainThenRotationRadial, RotationSTE  # noqa: E402
from losses import build_loss, reconstruction_loss  # noqa: E402
from train_config import load_train_config  # noqa: E402
import train_rqvae as entry  # noqa: E402

OUT = Path(__file__).resolve().parent
EPOCHS = int(__import__("os").environ.get("ISSUE645_EPOCHS", "30"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def reconstruction(model, encoded, quantized, mode):
    if mode == "hybrid_scaled":  # #632 control
        single = RotationSTE.apply(encoded, quantized.detach())
        return model.decoder(single + (quantized - quantized.detach()))
    if mode == "serial":  # issue text: rotation-first
        cumulative = encoded.detach() + (quantized - quantized.detach())
        return model.decoder(RotationSTE.apply(cumulative, quantized.detach()))
    if mode == "reverse":  # round 2: chain-first
        return model.decoder(ChainThenRotation.apply(encoded, quantized))
    if mode == "serial_radial":  # round 3 candidate: keep the radial VJP outside the chain
        return model.decoder(ChainThenRotationRadial.apply(encoded, quantized))
    raise ValueError(mode)


def diagnostics(model, probe):
    model.eval()
    with torch.no_grad():
        encoded = model.encoder(probe)
        quantized, parts, _, tokens = model.rq(encoded)
        e_norm = float(encoded.norm(dim=-1).mean())
        q_norm = float(quantized.norm(dim=-1).mean())
        qr = float((quantized.norm(dim=-1) / encoded.norm(dim=-1).clamp_min(1e-8)).mean())
        levels = [int(len(set(tokens[:, i].tolist()))) for i in range(tokens.shape[1])]

    # Decoder gradient at the hard cumulative Q (same for every path).
    q_leaf = quantized.detach().requires_grad_(True)
    recon = model.decoder(q_leaf)
    g = torch.autograd.grad(reconstruction_loss(recon, probe), q_leaf)[0]

    # Per-level residual chain VJP on a fresh graph.
    e_chain = encoded.detach().requires_grad_(True)
    q_chain = model.rq(e_chain)[0]
    chain = torch.autograd.grad(q_chain, e_chain, g)[0]

    # Cumulative rotation VJP on another fresh graph, same g.
    e_rot = encoded.detach().requires_grad_(True)
    rot = torch.autograd.grad(
        RotationSTE.apply(e_rot, quantized.detach()), e_rot, g)[0]

    # Serial composite: J_chain^T(rot VJP).
    e_comp = encoded.detach().requires_grad_(True)
    q_comp = model.rq(e_comp)[0]
    comp = torch.autograd.grad(q_comp, e_comp, rot)[0]

    cos = float(F.cosine_similarity(chain.flatten(1), rot.flatten(1), dim=-1).mean())

    def split(v):
        u = encoded.detach() / encoded.detach().norm(dim=-1, keepdim=True).clamp_min(1e-12)
        radial = (v * u).sum(-1, keepdim=True) * u
        tangential = v - radial
        return float(radial.norm()), float(tangential.norm())

    chain_rad, chain_tan = split(chain)
    rot_rad, rot_tan = split(rot)
    comp_rad, comp_tan = split(comp)

    # Commitment gradient to the encoder output (parts path, fresh graph).
    e_commit = encoded.detach().requires_grad_(True)
    commit_parts = model.rq(e_commit)[1]
    commit = sum(p[0] for p in commit_parts) / len(commit_parts)
    commit_grad = torch.autograd.grad(commit, e_commit)[0]

    return {
        "e_norm": e_norm,
        "q_norm": q_norm,
        "qr": qr,
        "levels": levels,
        "chain_norm": float(chain.norm()),
        "rot_norm": float(rot.norm()),
        "comp_norm": float(comp.norm()),
        "rot_over_chain": float(rot.norm() / chain.norm().clamp_min(1e-12)),
        "comp_over_chain": float(comp.norm() / chain.norm().clamp_min(1e-12)),
        "cos_chain_rot": cos,
        "chain_radial": chain_rad, "chain_tangential": chain_tan,
        "rot_radial": rot_rad, "rot_tangential": rot_tan,
        "comp_radial": comp_rad, "comp_tangential": comp_tan,
        "commit_norm": float(commit_grad.norm()),
    }


def main():
    torch.manual_seed(entry.SEED)
    emb = np.load(REPO / "stage1_GeneEmbedding/output_2018/sentence_t5.npy")
    ids = np.unique(pd.read_parquet(
        REPO / "results/stage0_build_parquet_2018/train.parquet")["target"].to_numpy(np.int64))
    train = torch.from_numpy(emb)[torch.from_numpy(ids)].to(DEVICE)
    probe = train[:4096].clone()
    loader = DataLoader(TensorDataset(train), batch_size=entry.BATCH_SIZE_PER_RANK, shuffle=True)
    config = load_train_config(TREE / "config/train_config.json")
    base = RQVAE(entry._tokenizer_config(), in_dim=emb.shape[1]).to(DEVICE)
    entry.initialize_tiger_weights(base)
    with torch.no_grad():
        base.init_codebook(train)
    criterion = build_loss(config)

    rows = []
    for mode in ("hybrid_scaled", "serial_radial"):
        model = copy.deepcopy(base)
        opt = torch.optim.AdamW(model.parameters(), lr=entry.LR, weight_decay=entry.WEIGHT_DECAY)
        total_steps = 1000 * len(loader)
        warmup_steps = entry.WARMUP_EPOCHS * len(loader)

        def lr_lambda(step):
            if warmup_steps > 0 and step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            return max(0.0, float(total_steps - step) / float(total_steps - warmup_steps))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        for epoch in range(1, EPOCHS + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            for (batch,) in loader:
                encoded = model.encoder(batch)
                quantized, parts, _, _ = model.rq(encoded)
                recon = reconstruction(model, encoded, quantized, mode)
                loss, _ = criterion(recon, batch, parts)
                (loss / len(loader)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), entry.GRADIENT_CLIP_NORM)
            opt.step()
            sched.step()
            if epoch <= 5 or epoch % 5 == 0:
                row = {"epoch": epoch, "mode": mode, **diagnostics(model, probe)}
                rows.append(row)
                print({k: (f"{v:.4e}" if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    (OUT / "vjp_diagnosis.json").write_text(json.dumps(rows, indent=2))
    print("wrote", OUT / "vjp_diagnosis.json")


if __name__ == "__main__":
    main()
