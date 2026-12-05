"""Issue #649 short control: #632 reconstruction, layer-2 commitment path only.

Same weights, item order, init, optimiser and LR schedule.  The reconstruction
path and hard SID are unchanged; the only switch is RQLayer.commitment_direct,
which moves the layer-2+ commitment gradient from the previous layers'
RotationSTE path to the direct `e - sg(previous hard codes)` path.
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

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_rot2_rq"
sys.path.insert(0, str(TREE))
from model.model import RQVAE  # noqa: E402
from losses import build_loss  # noqa: E402
from train_config import load_train_config  # noqa: E402
import train_rqvae as entry  # noqa: E402

OUT = Path(__file__).resolve().parent
EPOCHS = int(__import__("os").environ.get("ISSUE649_EPOCHS", "30"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    torch.manual_seed(entry.SEED)
    emb = np.load(REPO / "stage1_GeneEmbedding/output_2018/sentence_t5.npy")
    ids = np.unique(pd.read_parquet(
        REPO / "results/stage0_build_parquet_2018/train.parquet")["target"].to_numpy(np.int64))
    train = torch.from_numpy(emb)[torch.from_numpy(ids)].to(DEVICE)
    probe = train[:8096].clone()
    loader = DataLoader(TensorDataset(train), batch_size=entry.BATCH_SIZE_PER_RANK, shuffle=True)
    config = load_train_config(TREE / "config/train_config.json")
    base = RQVAE(entry._tokenizer_config(), in_dim=emb.shape[1]).to(DEVICE)
    entry.initialize_tiger_weights(base)
    with torch.no_grad():
        base.init_codebook(train)
    criterion = build_loss(config)

    rows = []
    for mode, direct in (("control", False), ("direct", True)):
        model = copy.deepcopy(base)
        model.rq.commitment_direct = direct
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
            loss_acc = 0.0
            for (batch,) in loader:
                reconstructed, parts, _, _ = model(batch)
                loss, _ = criterion(reconstructed, batch, parts)
                (loss / len(loader)).backward()
                loss_acc += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), entry.GRADIENT_CLIP_NORM)
            opt.step()
            sched.step()
            if epoch <= 5 or epoch % 5 == 0:
                model.eval()
                with torch.no_grad():
                    tokens = model.get_indices(probe)
                    levels = [int(len(set(tokens[:, i].tolist()))) for i in range(tokens.shape[1])]
                    encoded = model.encoder(probe)
                    quantized, _, _, _ = model.rq(encoded)
                    qr = float((quantized.norm(dim=-1) / encoded.norm(dim=-1).clamp_min(1e-8)).mean())
                row = {"epoch": epoch, "mode": mode, "loss": round(loss_acc, 6),
                       "levels": levels, "qr": round(qr, 4)}
                rows.append(row)
                print(row, flush=True)
    (OUT / "short_control.json").write_text(json.dumps(rows, indent=2))
    print("wrote", OUT / "short_control.json")


if __name__ == "__main__":
    main()
