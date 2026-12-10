"""Issue #1047 CACI effectiveness gate for one tree, on train_ids only."""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

tree = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(tree))
import train_rqvae as T  # noqa: E402
import caci  # noqa: E402
from model import RQVAE  # noqa: E402

with np.load(T.CACI_CALIBRATION, allow_pickle=False) as data:
    calibration = {k: data[k] for k in ("raw", "curvatures", "block_scales", "valid")}
full = T.load_embeddings(T.EMBEDDING_FILE)
train_ids = np.unique(pd.read_parquet(T.TRAIN_FILE)["target"].to_numpy(dtype=np.int64))
embeddings = torch.from_numpy(full[train_ids]).float()
model = RQVAE(T._tokenizer_config(), in_dim=int(embeddings.shape[1]))
model.init_codebook(embeddings)
model.eval()
with torch.no_grad():
    encoded = model.encoder(embeddings)
    layer = model.rq.vq_layers[0]
    old = layer.get_code_embs().detach().clone()
    old_assign = torch.argmin(layer._distances(encoded), dim=-1)
info = caci.apply_initial_codebook(model, embeddings, calibration, item_ids=train_ids)
with torch.no_grad():
    layer = model.rq.vq_layers[0]
    new = layer.get_code_embs().detach().clone()
    new_assign = torch.argmin(layer._distances(encoded), dim=-1)
    nearest_old = layer._distances(encoded).gather(1, old_assign[:, None]).squeeze(1)
    nearest_new = layer._distances(encoded).gather(1, new_assign[:, None]).squeeze(1)
index_change = float((old_assign != new_assign).float().mean())
change = float(((nearest_old - nearest_new).abs() > 1e-6).float().mean())
dist = torch.cdist(new, old)
chamfer = float(0.5 * (dist.min(dim=1).values.mean() + dist.min(dim=0).values.mean()) / (old.norm(dim=1).mean() + 1e-12))
max_disp = float(dist.min(dim=1).values.max())
w, degenerate = caci.weights(calibration)
w = w[train_ids]
payload = {
    "schema": "genrec.issue1047.caci_gate/1",
    "tree": tree.name,
    "rule_id": caci.RULE_ID,
    "degenerate": bool(degenerate),
    "train_items": int(len(train_ids)),
    "kappa": caci.kappa(calibration["curvatures"]),
    "w_min": float(w.min()), "w_p50": float(np.median(w)), "w_max": float(w.max()),
    "l1_assignment_change_share": change,
    "l1_index_change_share_label_sensitive": index_change,
    "l1_chamfer_relative": chamfer,
    "l1_max_center_displacement": max_disp,
    "mean_abs_nearest_distance_shift": float((nearest_old - nearest_new).abs().mean()),
    "gate": change >= 0.05,
}
out = Path(__file__).resolve().parent / f"gate_{tree.name.split('graph')[1].split('_')[0]}.json"
out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=1))
print(out)
