"""Issue #960: checkpoint reload and per-level occupancy for the formal PAT Stage2."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_pat_rq"
RUN = REPO / ("results/stage2_RQ-VAE/_runs/"
              "stage2_6d2ae99f390744708f238149ef41d471/TIGER_2018_pat_rq/result")
sys.path.insert(0, str(TREE))
import diagnostics  # noqa: E402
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
trainer_sid = np.load(RUN / "sids_for_hgrec.npy").astype(np.int64)[:, :3]
payload = json.loads((RUN / "item_sids.json").read_text())
official_sid = np.asarray([payload[str(i)][:3] for i in range(len(payload))], dtype=np.int64)
manifest = json.loads((RUN / "export_manifest.json").read_text())
frame = pd.read_parquet(trainer.TRAIN_FILE)
counts = frame["target"].value_counts()
pop = np.zeros(len(embeddings), dtype=np.float32)
pop[counts.index.to_numpy(dtype=np.int64)] = counts.to_numpy(dtype=np.float32)
pop_bar = torch.from_numpy(pop / pop.mean())
levels = []
for level in range(tokens.shape[1]):
    used = np.unique(tokens[:, level]).size
    levels.append({"level": level, "used_codes": int(used),
                   "codebook_size": int(model.rq.codebook_sizes[level])})
triples = len(np.unique(tokens, axis=0))
result = {
    "checkpoint": str((RUN / "rqvae_best.pth").relative_to(REPO)),
    "sid": str((RUN / "item_sids.json").relative_to(REPO)),
    "items": int(len(tokens)),
    "differing_items": int((tokens != official_sid).any(axis=1).sum()),
    "differing_items_vs_trainer_export": int((tokens != trainer_sid).any(axis=1).sum()),
    "export_manifest": {key: manifest.get(key) for key in
                        ("differing_items", "original_differing_items",
                         "rewritten_from_checkpoint", "same_l1", "same_l3",
                         "tokens_match", "checkpoint_sha256", "sid_sha256")},
    "triple_collision": float(1.0 - triples / len(tokens)),
    "unique_triples": int(triples),
    "levels": levels,
    "checkpoint_collision": float(checkpoint.get("collision")),
    "checkpoint_epoch": checkpoint.get("epoch"),
    "popularity": diagnostics.popularity_diagnostics(torch.from_numpy(tokens), pop_bar),
    "checkpoint_popularity": checkpoint.get("popularity"),
    "pat": {k: v for k, v in (checkpoint.get("pat") or {}).items() if k != "ema_readout"},
}
out = REPO / "results/research/issue960/stage2_reload.json"
out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps({k: result[k] for k in
                  ("items", "differing_items", "triple_collision", "levels",
                   "checkpoint_collision", "checkpoint_epoch")}, indent=1))
print("popularity", result["popularity"]["entropy"], result["popularity"]["top20_share"])
