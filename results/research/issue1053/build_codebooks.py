"""Extract the Phase 1 L1 codebooks used by the issue #1053 target-space proxy.

Run with the Stage2 interpreter:
    /home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 \
        results/research/issue1053/build_codebooks.py

The extracted `codebooks.npz` is a derived, gitignored intermediate.  The
archived checkpoints are read-only and are not modified.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent

RUNS = {
    "wedge": "results/stage2_RQ-VAE/_runs/stage2_1b91f51ad94b491189cefb1f41513e9f/"
             "TIGER_2018_graphwedge_singlecard_calib_rq/result/rqvae_best.pth",
    "m4": "results/stage2_RQ-VAE/_runs/stage2_db78d03fd04641029270046293d14185/"
          "TIGER_2018_graphm4_singlecard_calib_rq/result/rqvae_best.pth",
    "m3": "results/stage2_RQ-VAE/_runs/stage2_0faa5b5375164d619d9e260b7feb864a/"
          "TIGER_2018_graphm3_singlecard_calib_rq/result/rqvae_best.pth",
    "recip": "results/stage2_RQ-VAE/_runs/stage2_e470cad7baa2487290563e27dc69d40d/"
             "TIGER_2018_graphrecip_k64_base_rq/result/rqvae_best.pth",
    "ffl": "results/stage2_RQ-VAE/_runs/stage2_8d6d008a83c0443f9f290108b570245c/"
           "TIGER_2018_graphffl_singlecard_calib_rq/result/rqvae_best.pth",
}


def main() -> None:
    codebooks = {}
    for motif, relative in RUNS.items():
        payload = torch.load(ROOT / relative, map_location="cpu")
        codebooks[motif] = (
            payload["state_dict"]["rq.vq_layers.0.embed.weight"]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )
    np.savez_compressed(OUT / "codebooks.npz", **codebooks)
    print("wrote", OUT / "codebooks.npz", {m: v.shape for m, v in codebooks.items()})


if __name__ == "__main__":
    main()
