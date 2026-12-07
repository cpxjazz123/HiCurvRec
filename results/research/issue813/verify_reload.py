"""Verify the Issue #813 formal Stage2 checkpoint reload reproduces the SID."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path("/fs04/ar57/wenyu/GeneRec")
ARM = "TIGER_2018_hidvae_rq"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="stage2_<id>")
    args = parser.parse_args()
    run = REPO / "results/stage2_RQ-VAE/_runs" / args.run / ARM
    src = run / "src"
    sys.path.insert(0, str(src))
    import train_rqvae as trainer  # noqa: E402
    from hidvae import HiDVAEStack  # noqa: E402

    embeddings = trainer.load_embeddings(trainer.EMBEDDING_FILE)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    all_embeddings = torch.from_numpy(embeddings).to(device)
    config = trainer._tokenizer_config()
    model = HiDVAEStack(
        config, in_dim=embeddings.shape[1], tag_dim=embeddings.shape[1],
        level_sizes=trainer.TAG_LEVEL_SIZES,
    ).to(device)
    checkpoint = torch.load(run / "result/rqvae_best.pth", map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    with torch.no_grad():
        restored = model.tokenizer.get_indices(all_embeddings).cpu().numpy().astype(np.int64)
    exported = np.load(run / "result/sids_for_hgrec.npy").astype(np.int64)[:, :3]
    differing = int((restored != exported).any(axis=1).sum())
    stored = checkpoint.get("hidvae") or {}
    result = {
        "run_id": args.run,
        "checkpoint": str(run / "result/rqvae_best.pth"),
        "exported_sid": str(run / "result/sids_for_hgrec.npy"),
        "items": int(len(exported)),
        "differing_items": differing,
        "raw_collision": float(1.0 - len(np.unique(restored, axis=0)) / len(restored)),
        "tag_hierarchy": stored.get("tag_hierarchy"),
        "reported_raw_collision": stored.get("raw_collision"),
        "reported_raw_unique": stored.get("raw_unique"),
    }
    out = REPO / "results/research/issue813/reload.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if differing != 0:
        raise SystemExit("checkpoint reload changed semantic SIDs")


if __name__ == "__main__":
    main()
