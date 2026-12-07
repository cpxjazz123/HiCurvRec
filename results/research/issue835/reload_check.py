"""Issue #835 checkpoint reload audit for the immutable DRQ-VAE+CL run.

Compares the checkpoint's own token inference with both exports:
* ``sids_for_hgrec.npy`` — the trainer's high-precision export (must differ 0);
* ``item_sids.json`` — the framework's default-precision re-export used by
  Stage 3 (the export manifest records its ``original_differing_items``).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
RUN = REPO / "results/stage2_RQ-VAE/_runs/stage2_66c716ed7e5942458489c8efca7191cf/TIGER_2018_drqcl_rq"
SRC = RUN / "src"
RESULT = RUN / "result"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import train_rqvae as trainer  # noqa: E402
from model import RQVAE  # noqa: E402


def main() -> None:
    embeddings = trainer.load_embeddings(trainer.EMBEDDING_FILE)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = RQVAE(trainer._tokenizer_config(), in_dim=embeddings.shape[1]).to(device)
    checkpoint = torch.load(RESULT / "rqvae_best.pth", map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    with torch.no_grad():
        restored = model.get_indices(
            torch.from_numpy(embeddings).to(device)).cpu().numpy().astype(np.int64)
    exported = np.load(RESULT / "sids_for_hgrec.npy").astype(np.int64)[:, :3]
    payload = json.loads((RESULT / "item_sids.json").read_text())
    final = np.array([payload[str(i)][:3] for i in sorted(map(int, payload))], dtype=np.int64)
    result = {
        "checkpoint": str((RESULT / "rqvae_best.pth").relative_to(REPO)),
        "trainer_export": str((RESULT / "sids_for_hgrec.npy").relative_to(REPO)),
        "stage3_sid": str((RESULT / "item_sids.json").relative_to(REPO)),
        "items": int(len(exported)),
        "differing_items_vs_trainer_export": int((restored != exported).any(axis=1).sum()),
        "differing_items_vs_stage3_sid": int((restored != final).any(axis=1).sum()),
        "raw_collision": float(1.0 - len(np.unique(restored, axis=0)) / len(restored)),
        "reported_collision": checkpoint.get("collision"),
        "drq": checkpoint.get("drq"),
    }
    output = REPO / "results/research/issue835/reload.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in
                      ("items", "differing_items_vs_trainer_export",
                       "differing_items_vs_stage3_sid", "raw_collision",
                       "reported_collision")}, indent=1))
    if result["differing_items_vs_trainer_export"] != 0:
        raise SystemExit("checkpoint reload changed the trainer's semantic SIDs")


if __name__ == "__main__":
    main()
