"""Issue #645 short control: parallel (#632) vs serial reconstruction VJP.

Same weights, item order, initialisation, optimiser and seed.  The script
isolates the reconstruction path:

* forward: the decoder input value must stay the cumulative hard Q for every
  mode (chain, #632 hybrid, round-1 rotation-first serial, round-2 reverse);
* reverse: the round-1 serial equals J_chain^T (J_rotation^T g), the round-2
  reverse equals J_rotation^T (J_chain^T g), and the identity-rotation case
  carries one chain gradient, not two;
* one update and a 300-epoch mirror (same 1000-epoch LR schedule as the
  trainer) compare first-step SID and the per-level occupancy trajectory with
  the #632 chain and hybrid controls.  Round 1 collapsed (qr 1.0 -> 7.2,
  levels 1/5); round 2 keeps qr ~1.0 and is the formal candidate.
"""
from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_rot2_rq"
sys.path.insert(0, str(TREE))
from model.model import RQVAE  # noqa: E402
from model.rot import ChainThenRotation, RotationSTE  # noqa: E402
from losses import build_loss, reconstruction_loss  # noqa: E402
from train_config import load_train_config  # noqa: E402
import train_rqvae as entry  # noqa: E402

OUT = Path(__file__).resolve().parent
MAX_EPOCHS = int(os.environ.get("ISSUE645_EPOCHS", "300"))
MODES = tuple(os.environ.get("ISSUE645_MODES", "chain,hybrid_scaled,serial,serial_unit,reverse").split(","))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def reconstruction(model, encoded, quantized, mode):
    if mode == "chain":
        return model.decoder(quantized)
    if mode == "hybrid_scaled":  # #632: rotation VJP and chain VJP in parallel
        single = RotationSTE.apply(encoded, quantized.detach())
        return model.decoder(single + (quantized - quantized.detach()))
    if mode == "serial":  # #645: rotation first, then the per-level chain
        cumulative = encoded.detach() + (quantized - quantized.detach())
        return model.decoder(RotationSTE.apply(cumulative, quantized.detach()))
    if mode == "serial_unit":  # diagnostic: serial composition without the norm ratio
        cumulative = encoded.detach() + (quantized - quantized.detach())
        return model.decoder(RotationSTE.apply(cumulative, quantized.detach(), True))
    if mode == "reverse":  # diagnostic: chain first, then the cumulative rotation
        return model.decoder(ChainThenRotation.apply(encoded, quantized))
    raise ValueError(mode)


def fixed_weights():
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    emb = np.load(REPO / "stage1_GeneEmbedding/output_2018/sentence_t5.npy")
    config = load_train_config(TREE / "config/train_config.json")
    model = RQVAE(entry._tokenizer_config(), in_dim=emb.shape[1])
    entry.initialize_tiger_weights(model)
    x = torch.from_numpy(emb[:8]).float().to(DEVICE)
    model.to(DEVICE).train()
    criterion = build_loss(config)
    rows = {}
    encoder_grads = {}
    sids = {}
    for mode in ("chain", "hybrid_scaled", "serial", "reverse"):
        model.zero_grad(set_to_none=True)
        encoded = model.encoder(x)
        quantized, parts, _, tokens = model.rq(encoded)
        if mode == "chain":
            decoder_input = quantized
        elif mode == "hybrid_scaled":
            decoder_input = (RotationSTE.apply(encoded, quantized.detach())
                             + (quantized - quantized.detach()))
        elif mode == "serial":
            serial_input = encoded.detach() + (quantized - quantized.detach())
            decoder_input = RotationSTE.apply(serial_input, quantized.detach())
        elif mode == "reverse":
            decoder_input = ChainThenRotation.apply(encoded, quantized)
        else:
            raise ValueError(mode)
        recon = model.decoder(decoder_input)
        total, _ = criterion(recon, x, parts)
        total.backward()
        encoder_grads[mode] = model.encoder.mlp[1].weight.grad.detach().clone()
        sids[mode] = tokens.detach().cpu()
        rows[mode] = {
            "decoder_input": decoder_input.detach().cpu(),
            "total": float(total.detach()),
            "recon": float(reconstruction_loss(recon, x).detach()),
        }
        model.zero_grad(set_to_none=True)
    # The cumulative rotation's VJP must be composed with the chain, not added to it.
    encoded = model.encoder(x).detach().requires_grad_(True)
    quantized = model.rq(encoded)[0]
    g = torch.randn_like(quantized)
    q0 = quantized.detach()
    e_rot = encoded.detach().clone().requires_grad_(True)
    g_rot = torch.autograd.grad(RotationSTE.apply(e_rot, q0), e_rot, g)[0]
    e_chain = encoded.detach().clone().requires_grad_(True)
    chain_vjp_raw = torch.autograd.grad(model.rq(e_chain)[0], e_chain, g)[0]
    e_chain_serial = encoded.detach().clone().requires_grad_(True)
    chain_vjp = torch.autograd.grad(model.rq(e_chain_serial)[0], e_chain_serial, g_rot)[0]
    serial_input = encoded.detach() + (quantized - quantized.detach())
    serial_decoder_input = RotationSTE.apply(serial_input, quantized.detach())
    serial_vjp = torch.autograd.grad(serial_decoder_input, encoded, g, retain_graph=True)[0]
    hybrid_decoder_input = (RotationSTE.apply(encoded, quantized.detach())
                            + (quantized - quantized.detach()))
    hybrid_vjp = torch.autograd.grad(hybrid_decoder_input, encoded, g, retain_graph=True)[0]
    e_rot2 = encoded.detach().clone().requires_grad_(True)
    chain_then_rotation = torch.autograd.grad(
        RotationSTE.apply(e_rot2, q0), e_rot2, chain_vjp_raw)[0]
    enc_rev = encoded.detach().clone().requires_grad_(True)
    q_rev = model.rq(enc_rev)[0]
    reverse_decoder_input = ChainThenRotation.apply(enc_rev, q_rev)
    reverse_vjp = torch.autograd.grad(reverse_decoder_input, enc_rev, g)[0]
    return {
        "sid_equal_hybrid_serial": bool(torch.equal(sids["hybrid_scaled"], sids["serial"])),
        "sid_equal_chain_serial": bool(torch.equal(sids["chain"], sids["serial"])),
        "decoder_value_max_abs_hybrid_vs_serial": float(
            (rows["hybrid_scaled"]["decoder_input"] - rows["serial"]["decoder_input"]).abs().max()),
        "recon_equal_hybrid_vs_serial": float(abs(rows["hybrid_scaled"]["recon"] - rows["serial"]["recon"])),
        "total_equal_hybrid_vs_serial": float(abs(rows["hybrid_scaled"]["total"] - rows["serial"]["total"])),
        "serial_vjp_vs_composite_max_abs": float((serial_vjp - chain_vjp).abs().max()),
        "hybrid_vjp_vs_composite_max_abs": float((hybrid_vjp - chain_vjp).abs().max()),
        "reverse_vjp_vs_chain_then_rotation_max_abs": float((reverse_vjp - chain_then_rotation).abs().max()),
        "vjp_norms": {
            "composite": float(chain_vjp.norm()),
            "serial": float(serial_vjp.norm()),
            "hybrid": float(hybrid_vjp.norm()),
            "reverse": float(reverse_vjp.norm()),
        },
        "encoder_grad_norms_after_loss": {k: float(v.norm()) for k, v in encoder_grads.items()},
    }


def mirror_trajectory():
    torch.manual_seed(entry.SEED)
    emb = np.load(REPO / "stage1_GeneEmbedding/output_2018/sentence_t5.npy")
    ids = np.unique(pd.read_parquet(REPO / "results/stage0_build_parquet_2018/train.parquet")["target"].to_numpy(np.int64))
    train = torch.from_numpy(emb)[torch.from_numpy(ids)].to(DEVICE)
    loader = DataLoader(TensorDataset(train), batch_size=entry.BATCH_SIZE_PER_RANK, shuffle=True)
    config = load_train_config(TREE / "config/train_config.json")
    base = RQVAE(entry._tokenizer_config(), in_dim=emb.shape[1]).to(DEVICE)
    entry.initialize_tiger_weights(base)
    with torch.no_grad():
        base.init_codebook(train)
    criterion = build_loss(config)

    def occupancy(model):
        with torch.no_grad():
            tokens = model.get_indices(train[:8096])
        return [int(len(set(tokens[:, i].tolist()))) for i in range(tokens.shape[1])]

    rows = []
    for mode in MODES:
        model = copy.deepcopy(base)
        opt = torch.optim.AdamW(model.parameters(), lr=entry.LR, weight_decay=entry.WEIGHT_DECAY)
        total_steps = 1000 * len(loader)
        warmup_steps = entry.WARMUP_EPOCHS * len(loader)

        def lr_lambda(step):
            if warmup_steps > 0 and step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            return max(0.0, float(total_steps - step) / float(total_steps - warmup_steps))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        for epoch in range(1, MAX_EPOCHS + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            loss_acc = 0.0
            for (batch,) in loader:
                encoded = model.encoder(batch)
                quantized, parts, _, _ = model.rq(encoded)
                recon = reconstruction(model, encoded, quantized, mode)
                loss, _ = criterion(recon, batch, parts)
                (loss / len(loader)).backward()
                loss_acc += float(loss.detach())
            grad_norm = float(torch.sqrt(sum((p.grad.pow(2).sum() for p in model.encoder.parameters() if p.grad is not None), torch.tensor(0.0, device=DEVICE))))
            torch.nn.utils.clip_grad_norm_(model.parameters(), entry.GRADIENT_CLIP_NORM)
            opt.step()
            sched.step()
            if epoch <= 5 or epoch % 25 == 0:
                with torch.no_grad():
                    e = model.encoder(train[:4096])
                    q = model.rq(e)[0]
                    ne = e.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    nq = q.norm(dim=-1, keepdim=True)
                    qr = float((nq / ne).mean())
                row = {"epoch": epoch, "mode": mode, "loss": round(loss_acc, 6),
                       "enc_grad_norm": round(grad_norm, 4), "qr": round(qr, 4),
                       "levels": occupancy(model)}
                rows.append(row)
                print(row, flush=True)
    name = "trajectory.json" if MAX_EPOCHS == 300 else f"trajectory_{MAX_EPOCHS}.json"
    (OUT / name).write_text(json.dumps(rows, indent=2))
    return rows


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    result = {"fixed_weights": fixed_weights()}
    print(json.dumps(result, indent=2))
    (OUT / "short_control.json").write_text(json.dumps(result, indent=2))
    mirror_trajectory()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
