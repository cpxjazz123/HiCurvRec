"""Verify a HiD-VAE smoke checkpoint reload reproduces the exported SID.

``python3.9 scripts/verify_reload.py [run_dir]`` defaults to the Issue #811
smoke directory; Issue #817 points it at ``results/research/issue817/run``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
REPO = TREE.parents[2]
if str(TREE) not in sys.path:
    sys.path.insert(0, str(TREE))

import train_rqvae as trainer  # noqa: E402
from hidvae import HiDVAEStack  # noqa: E402

SMOKE = (Path(sys.argv[1]).resolve() if len(sys.argv) > 1
         else REPO / "results" / "research" / "issue811" / "smoke")


def main() -> None:
    embeddings = trainer.load_embeddings(trainer.EMBEDDING_FILE)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    all_embeddings = torch.from_numpy(embeddings).to(device)
    config = trainer._tokenizer_config()
    model = HiDVAEStack(
        config, in_dim=embeddings.shape[1], tag_dim=embeddings.shape[1],
        level_sizes=trainer.TAG_LEVEL_SIZES,
    ).to(device)
    checkpoint = torch.load(SMOKE / "rqvae_best.pth", map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    with torch.no_grad():
        restored = model.tokenizer.get_indices(all_embeddings).cpu().numpy().astype(np.int64)
    exported = np.load(SMOKE / "sids_for_hgrec.npy").astype(np.int64)[:, :3]
    differing = int((restored != exported).any(axis=1).sum())
    stored = checkpoint.get("hidvae") or {}
    result = {
        "checkpoint": str(SMOKE / "rqvae_best.pth"),
        "exported_sid": str(SMOKE / "sids_for_hgrec.npy"),
        "items": int(len(exported)),
        "differing_items": differing,
        "raw_collision": float(1.0 - len(np.unique(restored, axis=0)) / len(restored)),
        "tag_hierarchy": stored.get("tag_hierarchy"),
        "reported_raw_collision": stored.get("raw_collision"),
        "reported_raw_unique": stored.get("raw_unique"),
    }
    (SMOKE / "reload.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if differing != 0:
        raise SystemExit("checkpoint reload changed semantic SIDs")


if __name__ == "__main__":
    main()
