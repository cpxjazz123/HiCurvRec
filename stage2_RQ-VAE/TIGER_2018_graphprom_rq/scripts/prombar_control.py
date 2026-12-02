"""Issue #467: compare L3 prombar with a direct degree replacement (no training)."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import graphprom as G
import train_rqvae as T
from model import RQVAE

def main() -> None:
    root = G.repo_root()
    adjacency, ids = G.load_graph(root)
    prom, valid, degrees = G.prominence(adjacency)
    embeddings = T.load_embeddings(T.EMBEDDING_FILE)
    frame = pd.read_parquet(T.TRAIN_FILE)
    train_ids = np.unique(frame["target"].to_numpy(dtype=np.int64))
    T.set_seed(T.SEED)
    model = RQVAE(T._tokenizer_config(), in_dim=embeddings.shape[1]).eval()
    T.initialize_tiger_weights(model)
    train_tensor = torch.from_numpy(embeddings[train_ids]).float()
    with torch.no_grad():
        model.init_codebook(train_tensor)
        encoded = model.encoder(train_tensor)
        l0 = model.rq.vq_layers[0]
        residual = encoded - l0.embed_code(torch.argmin(l0._distances(encoded), dim=-1))
        l1 = model.rq.vq_layers[1]
        residual = residual - l1.embed_code(torch.argmin(l1._distances(residual), dim=-1))
        l2 = model.rq.vq_layers[2]
        pi = l2.prom_assignment(l2._distances(residual))
    control = G.degree_replacement_control(pi, prom[train_ids], degrees[train_ids], valid[train_ids])
    payload = {
        "schema": "genrec.issue467.prombar_control/1", "candidate": T.ARM_NAME,
        "training_steps": 0, "rows": int(len(train_ids)),
        "prom_sha256": G.prom_sha256(prom, valid),
        "control": control,
    }
    out = root / "results" / "research" / "issue467" / "prombar_control.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out), "rows": payload["rows"],
                      "max_abs_difference": control["max_abs_difference"],
                      "mean_abs_difference": control["mean_abs_difference"],
                      "pearson": control["pearson"]}, indent=2))

if __name__ == "__main__":
    main()
