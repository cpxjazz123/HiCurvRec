"""Issue #899: verify the completed Stage2 checkpoint reload reproduces the SID."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

TREE = Path("/fs04/ar57/wenyu/GeneRec/stage2_RQ-VAE/reproduce/TIGER_2018_hyprq_rq")
REPO = TREE.parents[2]
if str(TREE) not in sys.path:
    sys.path.insert(0, str(TREE))
os.environ["GENREC_SINGLE_GPU"] = "1"

import train_rqvae as trainer  # noqa: E402
from model.model import RQVAE  # noqa: E402

RUN = Path("results/stage2_RQ-VAE/_runs/stage2_820b5311141f43b0a370521b519c1781/"
           "TIGER_2018_hyprq_rq/result")
RESULT = REPO / RUN


def main() -> None:
    embeddings = trainer.load_embeddings(trainer.EMBEDDING_FILE)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = RQVAE(trainer._tokenizer_config(), in_dim=embeddings.shape[1]).to(device)
    checkpoint = torch.load(RESULT / "rqvae_best.pth", map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    with torch.no_grad():
        tokens = model.get_indices(
            torch.from_numpy(embeddings).to(device), infer_use_sk=False
        ).cpu().numpy().astype(np.int64)
    exported = np.load(RESULT / "sids_for_hgrec.npy").astype(np.int64)
    payload = json.loads((RESULT / "item_sids.json").read_text(encoding="utf-8"))
    json_first3 = np.asarray([[int(v) for v in payload[str(i)][:3]]
                              for i in range(len(tokens))], dtype=np.int64)
    unique = int(len(np.unique(tokens, axis=0)))
    report = {
        "run_id": "stage2_820b5311141f43b0a370521b519c1781",
        "checkpoint": str(RUN / "rqvae_best.pth"),
        "checkpoint_sha256": __import__("hashlib").sha256(
            (RESULT / "rqvae_best.pth").read_bytes()).hexdigest(),
        "exported_sid": str(RUN / "sids_for_hgrec.npy"),
        "items": int(len(tokens)),
        "three_code_unique": unique,
        "three_code_collision": 1.0 - unique / len(tokens),
        "reload_differing_items": int((tokens != json_first3).any(axis=1).sum()),
        "legacy_npy_differing_items": int((tokens != exported[:, :3]).any(axis=1).sum()),
        "extended_unique": int(len(np.unique(exported, axis=0))),
    }
    out = REPO / "results/research/issue899/reload_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["reload_differing_items"]:
        raise SystemExit("checkpoint reload mismatch")


if __name__ == "__main__":
    main()
