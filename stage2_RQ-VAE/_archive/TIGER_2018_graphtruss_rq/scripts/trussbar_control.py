"""Issue #466: compare L2 trussbar with a direct degree replacement (no training)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphtruss as G  # noqa: E402
import train_rqvae as T  # noqa: E402
from model import RQVAE  # noqa: E402


def main() -> None:
    root = G.repo_root()
    adjacency, ids = G.load_graph(root)
    support, maxsup, truss, valid, degrees = G.edge_support(adjacency)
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
        layer0 = model.rq.vq_layers[0]
        residual = encoded - layer0.embed_code(torch.argmin(layer0._distances(encoded), dim=-1))
        layer1 = model.rq.vq_layers[1]
        pi = layer1.truss_assignment(layer1._distances(residual))
    control = G.degree_replacement_control(
        pi, truss[train_ids], degrees[train_ids], valid[train_ids]
    )
    payload = {
        "schema": "genrec.issue466.trussbar_control/1",
        "candidate": T.ARM_NAME,
        "training_steps": 0,
        "rows": int(len(train_ids)),
        "train_ids_sha256": hashlib.sha256(
            np.ascontiguousarray(train_ids).tobytes()
        ).hexdigest(),
        "truss_sha256": G.truss_sha256(truss, valid),
        "control": control,
    }
    out = root / "results" / "research" / "issue466" / "trussbar_control.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(out),
        "rows": payload["rows"],
        "codes": control["codes"],
        "max_abs_difference": control["max_abs_difference"],
        "mean_abs_difference": control["mean_abs_difference"],
        "pearson": control["pearson"],
    }, indent=2))


if __name__ == "__main__":
    main()
