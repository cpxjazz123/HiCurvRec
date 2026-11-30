"""Issue #354 group 1 activation: collab alignment on the final checkpoint + auxiliary losses."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
RUN = REPO / "results/stage2_RQ-VAE/_runs/stage2_fcc1b85f5fcf47af9ad6b8baefadba22/TIGER_2018_letter_rq"
sys.path.insert(0, str(RUN / "src"))
import train_rqvae as t  # noqa: E402
from model import RQVAE  # noqa: E402
from letter import LetterAux  # noqa: E402


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    emb = torch.from_numpy(np.load(REPO / "stage1_GeneEmbedding/output_2018/sentence_t5.npy").astype(np.float32))
    cfg = t._tokenizer_config()
    model = RQVAE(cfg, in_dim=emb.shape[1])
    ck = torch.load(RUN / "result/rqvae_best.pth", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["state_dict"], strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    aux = LetterAux(REPO, "TIGER_2018_letter_rq", emb, device, 1, 0)
    if "letter_proj" in ck:
        aux.proj.load_state_dict(ck["letter_proj"])
    with torch.no_grad():
        z = model.encoder(emb.to(device))
        proj = F.normalize(aux.proj(z), dim=-1)
        same = (proj * aux.collab).sum(-1)
        perm = torch.randperm(len(proj), device=proj.device)
        rnd = (proj * aux.collab[perm]).sum(-1)
        # usage entropy and max-code share per level
        usage = []
        for layer in model.rq.vq_layers:
            idx = torch.argmin(layer._distances(z), dim=-1)
            counts = torch.bincount(idx, minlength=layer.n_embed).float()
            p = counts / counts.sum()
            usage.append({"codes_used": int((counts > 0).sum()),
                          "entropy_bits": float(-(p * torch.log2(p + 1e-12)).sum()),
                          "max_share": float(p.max())})
    record = {
        "schema": "genrec.issue354.group1_activation/1",
        "run_id": "stage2_fcc1b85f5fcf47af9ad6b8baefadba22",
        "checkpoint_sha256": sha(RUN / "result/rqvae_best.pth"),
        "sid_sha256": sha(RUN / "result/item_sids.json"),
        "collab": {"cos_same_mean": float(same.mean()), "cos_random_mean": float(rnd.mean())},
        "usage": usage,
    }
    (OUT / "ACTIVATION_354_G1.json").write_text(json.dumps(record, indent=1))
    print(json.dumps(record, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
