"""Issue #1046: CACI weight and codebook diagnostics (no training)."""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
sys.path.insert(0, str(TREE))
import train_rqvae as T  # noqa: E402
import caci  # noqa: E402
from model import RQVAE  # noqa: E402

with np.load(T.CACI_CALIBRATION, allow_pickle=False) as data:
    calibration = {key: data[key] for key in ("raw", "curvatures", "block_scales", "valid")}
w, degenerate = caci.weights(calibration)
valid = np.asarray(calibration["valid"], dtype=bool)
wv = w[valid]
import pandas as pd  # noqa: E402
full_embeddings = T.load_embeddings(T.EMBEDDING_FILE)
train_ids = np.unique(pd.read_parquet(T.TRAIN_FILE)["target"].to_numpy(dtype=np.int64))
embeddings = torch.from_numpy(full_embeddings[train_ids]).float()
config = T._tokenizer_config()


def init_model(weighted: bool):
    torch.manual_seed(T.SEED)
    model = RQVAE(config, in_dim=int(embeddings.shape[1]))
    model.init_codebook(embeddings)
    if weighted:
        caci.apply_initial_codebook(model, embeddings, calibration, item_ids=train_ids)
    model.eval()
    with torch.no_grad():
        encoded = model.encoder(embeddings)
    centers = [layer.get_code_embs().detach().cpu().numpy() for layer in model.rq.vq_layers]
    return model, encoded, centers


base_model, encoded, base_centers = init_model(False)
caci_model, _, caci_centers = init_model(True)


def chamfer(a, b):
    distances = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    forward = distances.min(axis=1).mean()
    backward = distances.min(axis=0).mean()
    return float(0.5 * (forward + backward) / ((b ** 2).sum(-1).mean() + 1e-12))


levels = []
for level, (layer, old, new) in enumerate(zip(base_model.rq.vq_layers, base_centers, caci_centers)):
    with torch.no_grad():
        d_old = layer._distances(encoded)
        d_new = torch.cdist(encoded, torch.tensor(new, dtype=torch.float32)).pow(2)
    nearest_old = d_old.min(dim=1).values.numpy()
    nearest_new = d_new.min(dim=1).values.numpy()
    levels.append({
        "level": level,
        "centers": int(new.shape[0]),
        "finite": bool(np.isfinite(new).all()),
        "chamfer_relative": chamfer(new, old),
        "assignment_distance_changed_share": float((np.abs(nearest_old - nearest_new) > 1e-6).mean()),
        "mean_relative_distance_shift": float(np.mean(np.abs(nearest_old - nearest_new) / (np.abs(nearest_old) + 1e-12))),
        "baseline_unique_codes": int(len(np.unique(np.argmin(d_old.numpy(), axis=1)))),
        "caci_unique_codes": int(len(np.unique(np.argmin(d_new.numpy(), axis=1)))),
    })

payload = {
    "schema": "genrec.issue1046.caci_diag/1",
    "motif": "recip",
    "rule_id": caci.RULE_ID,
    "kappa": caci.kappa(calibration["curvatures"]),
    "degenerate": bool(degenerate),
    "valid": int(valid.sum()),
    "w_min": float(wv.min()), "w_p50": float(np.median(wv)), "w_max": float(wv.max()),
    "w_mean": float(wv.mean()), "w_unique": int(len(np.unique(wv))),
    "enhanced_share": float((wv > 1.0).mean()), "damped_share": float((wv < 1.0).mean()),
    "levels": levels,
}
out = ROOT / "results" / "research" / "issue1046" / "caci_diag_recip.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=1))
print(out)
