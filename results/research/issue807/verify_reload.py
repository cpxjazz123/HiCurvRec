"""Issue #807: verify the formal DRQCL checkpoint reproduces its exported SIDs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path("/fs04/ar57/wenyu/GeneRec")
TREE = REPO / "stage2_RQ-VAE" / "reproduce" / "TIGER_2018_drqcl_rq"
RESULT = REPO / "results" / "stage2_RQ-VAE" / "_runs" / "stage2_56cdbbd1e2be4f96bb5baf66b662bb96" / "TIGER_2018_drqcl_rq" / "result"
if str(TREE) not in sys.path:
    sys.path.insert(0, str(TREE))

import train_rqvae as trainer  # noqa: E402
from model import RQVAE  # noqa: E402


def main() -> None:
    embeddings = trainer.load_embeddings(trainer.EMBEDDING_FILE)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    all_embeddings = torch.from_numpy(embeddings).to(device)
    model = RQVAE(trainer._tokenizer_config(), in_dim=embeddings.shape[1]).to(device)
    checkpoint = torch.load(RESULT / "rqvae_best.pth", map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    with torch.no_grad():
        restored = model.get_indices(all_embeddings).cpu().numpy().astype(np.int64)
    exported = np.load(RESULT / "sids_for_hgrec.npy").astype(np.int64)[:, :3]
    differing = int((restored != exported).any(axis=1).sum())
    result = {
        "checkpoint": str(RESULT / "rqvae_best.pth"),
        "exported_sid": str(RESULT / "sids_for_hgrec.npy"),
        "items": int(len(exported)),
        "differing_items": differing,
        "raw_collision": float(1.0 - len(np.unique(restored, axis=0)) / len(restored)),
        "drq": checkpoint.get("drq"),
    }
    (Path(__file__).resolve().parent / "reload.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if differing != 0:
        raise SystemExit("checkpoint reload changed semantic SIDs")


if __name__ == "__main__":
    main()
