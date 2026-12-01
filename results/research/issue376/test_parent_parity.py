"""Issue #377: parent prefixes must equal the public RQ hard-assignment tokens.

Also demonstrates the factual boundary: Sinkhorn is enabled only on the last level by the
frozen RQLayer construction, so L1/L2 parents are argmin under the public path.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import torch
from types import SimpleNamespace

TREE = Path(__file__).resolve().parents[3] / "stage2_RQ-VAE/TIGER_2018_finehop_rq"
sys.path.insert(0, str(TREE))
from model import RQVAE  # noqa: E402
import finehop as F  # noqa: E402

RUN = Path(__file__).resolve().parents[3] / "results/stage2_RQ-VAE/_runs/stage2_b5142f27589242988f583ae2c6a1bffb/TIGER_2018_finehop_rq/result"


def _cfg():
    return SimpleNamespace(hidden_sizes=(512, 256, 128), codebook_num=3, codebook_size=(256, 256, 256),
                           codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def main() -> None:
    import numpy as np
    import pandas as pd
    model = RQVAE(_cfg(), in_dim=768)
    state = torch.load(RUN / "rqvae_best.pth", map_location="cpu")
    model.load_state_dict(state.get("state_dict", state))
    model.eval()
    embeddings = torch.from_numpy(np.load(Path(__file__).resolve().parents[3] /
                                          "stage1_GeneEmbedding/output_2018/sentence_t5.npy")).float()
    with torch.no_grad():
        z = model.encoder(embeddings)
        for layer in model.rq.vq_layers:
            layer._skip_ddp_reduce = True
        _, _, _, tokens = model.rq(z, infer_use_sk=False)
        h1_arg = model.rq.vq_layers[0]._distances(z).argmin(dim=1)
        q1 = model.rq.vq_layers[0].embed_code(h1_arg)
        h2_arg = model.rq.vq_layers[1]._distances(z - q1).argmin(dim=1)
        # last-level Sinkhorn, for the factual boundary
        layer3 = model.rq.vq_layers[2]
        cost = layer3._distances(z - q1 - model.rq.vq_layers[1].embed_code(h2_arg))
        layer3.train()
        sink = layer3._indices(cost, infer_use_sk=False)
        arg = cost.argmin(dim=1)
    payload = {
        "items": int(len(tokens)),
        "h1_mismatch": int((tokens[:, 0] != h1_arg).sum()),
        "h2_mismatch": int((tokens[:, 1] != h2_arg).sum()),
        "l1_use_sk": bool(model.rq.vq_layers[0].use_sk),
        "l2_use_sk": bool(model.rq.vq_layers[1].use_sk),
        "l3_use_sk": bool(model.rq.vq_layers[2].use_sk),
        "sinkhorn_vs_argmin_l3": int((sink != arg).sum()),
    }
    print(payload)
    if payload["h1_mismatch"] or payload["h2_mismatch"]:
        raise SystemExit("public parent prefix parity failed")


if __name__ == "__main__":
    main()
