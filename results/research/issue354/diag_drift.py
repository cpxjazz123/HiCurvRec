"""Diagnose the encoder drift: compare encoder output norms and behaviour magnitudes baseline vs a failing arm."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
BASE_RUN = REPO / "results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq"
GRIT_RUN = REPO / "results/stage2_RQ-VAE/_runs/stage2_2f8b0b32b65047a08fbfbf76883a975c/TIGER_2018_grit2_rq"


def load(run: Path, arm: str):
    import sys
    sys.path.insert(0, str(run / "src"))
    import importlib
    import train_rqvae as t
    importlib.reload(t)
    from model import RQVAE
    cfg = t._tokenizer_config()
    model = RQVAE(cfg, in_dim=768)
    ck = torch.load(run / "result/rqvae_best.pth", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["state_dict"], strict=True)
    return model.eval()


def main() -> int:
    import sys
    run = Path(sys.argv[1]).resolve()
    emb = torch.from_numpy(np.load(REPO / "stage1_GeneEmbedding/output_2018/sentence_t5.npy").astype(np.float32))
    model = load(run, run.name)
    with torch.no_grad():
        z = model.encoder(emb)
        norm = float(z.norm(dim=-1).mean())
        rq = model.rq(z)
    print(json.dumps({"run": run.name, "encoder_norm_mean": norm,
                      "quant_abs_mean": float(rq[0].abs().mean())}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
