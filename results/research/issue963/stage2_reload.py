"""Issue #963: CARD checkpoint reload, per-level occupancy and transform stats."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
SNAP = REPO / ("results/stage2_RQ-VAE/_runs/"
               "stage2_db3d2e910f02422bb0d41fea8a84ae9c/TIGER_2018_card_rq")
RUN = SNAP / "result"
sys.path.insert(0, str(SNAP / "src"))
import train_rqvae as trainer  # noqa: E402
from model.model import RQVAE  # noqa: E402

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
embeddings = trainer.load_embeddings(trainer.EMBEDDING_FILE)
features = torch.from_numpy(embeddings)
model = RQVAE(trainer._tokenizer_config(), in_dim=embeddings.shape[1]).to(device)
checkpoint = torch.load(RUN / "rqvae_best.pth", map_location=device)
model.load_state_dict(checkpoint["state_dict"])
model.eval()
with torch.no_grad():
    tokens = model.get_indices(features.to(device), infer_use_sk=False).cpu().numpy().astype(np.int64)
official = json.loads((RUN / "item_sids.json").read_text())
official_sid = np.asarray([official[str(i)][:3] for i in range(len(official))], dtype=np.int64)
trainer_sid = np.load(RUN / "sids_for_hgrec.npy").astype(np.int64)[:, :3]
manifest = json.loads((RUN / "export_manifest.json").read_text())
levels = []
for level in range(tokens.shape[1]):
    used = int(np.unique(tokens[:, level]).size)
    counts = np.bincount(tokens[:, level], minlength=model.rq.codebook_sizes[level])
    levels.append({"level": level, "used_codes": used,
                   "codebook_size": int(model.rq.codebook_sizes[level]),
                   "top1_share": float(counts.max() / counts.sum())})
triples = len(np.unique(tokens, axis=0))
a, b = model.nvq.kuma_params()
result = {
    "checkpoint": str((RUN / "rqvae_best.pth").relative_to(REPO)),
    "sid": str((RUN / "item_sids.json").relative_to(REPO)),
    "items": int(len(tokens)),
    "differing_items": int((tokens != official_sid).any(axis=1).sum()),
    "differing_items_vs_trainer_export": int((tokens != trainer_sid).any(axis=1).sum()),
    "triple_collision": float(1.0 - triples / len(tokens)),
    "unique_triples": int(triples),
    "levels": levels,
    "checkpoint_collision": float(checkpoint.get("collision")),
    "checkpoint_epoch": checkpoint.get("epoch"),
    "export_manifest": {key: manifest.get(key) for key in
                        ("differing_items", "original_differing_items",
                         "rewritten_from_checkpoint", "same_l1", "same_l3",
                         "tokens_match", "checkpoint_sha256", "sid_sha256")},
    "card": {"a_mean": float(a.mean()), "b_mean": float(b.mean()),
             "a_min": float(a.min()), "b_min": float(b.min()),
             "log_scale_mean": float(model.nvq.log_scale.mean()),
             "shift_abs_mean": float(model.nvq.shift.abs().mean())},
    "checkpoint_card": checkpoint.get("card"),
}
out = REPO / "results/research/issue963/stage2_reload.json"
out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
print(json.dumps({k: result[k] for k in
                  ("items", "differing_items", "triple_collision", "levels",
                   "checkpoint_collision", "export_manifest", "card")}, indent=1))
