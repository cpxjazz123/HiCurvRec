"""Issue #463: compare asymbar with a direct out+in rolebar control.

This is a readout-only diagnostic: it initializes the candidate's public L1
codebook with the frozen KMeans seed and computes the mass-weighted code
sequence for both signals.  No optimizer step is taken.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphasym as G  # noqa: E402
import train_rqvae as T  # noqa: E402
from model import RQVAE  # noqa: E402


def main() -> None:
    root = G.repo_root()
    forward, reverse, ids, metadata = G.load_directed_graph(root)
    asym, valid, out, inn = G.asymmetry(forward, reverse)
    total = out + inn

    embeddings = T.load_embeddings(T.EMBEDDING_FILE)
    frame = pd.read_parquet(T.TRAIN_FILE)
    train_ids = np.unique(frame["target"].to_numpy(dtype=np.int64))
    T.set_seed(T.SEED)
    model = RQVAE(T._tokenizer_config(), in_dim=embeddings.shape[1]).eval()
    train_tensor = torch.from_numpy(embeddings[train_ids]).float()
    with torch.no_grad():
        model.init_codebook(train_tensor)
        encoded = model.encoder(train_tensor)
        layer = model.rq.vq_layers[0]
        pi = layer.assignment_statistics(layer._distances(encoded))
    control = G.degree_replacement_control(
        pi, asym[train_ids], total[train_ids], valid[train_ids]
    )
    payload = {
        "schema": "genrec.issue463.asymbar_control/1",
        "candidate": "TIGER_2018_graphasym_rq",
        "rows": int(len(train_ids)),
        "eta": float(T.ASYMM_ETA),
        "training_steps": 0,
        "train_ids_sha256": __import__("hashlib").sha256(
            np.ascontiguousarray(train_ids).tobytes()
        ).hexdigest(),
        "control": control,
    }
    out_path = root / "results" / "research" / "issue463" / "asymbar_control.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(out_path),
        "rows": payload["rows"],
        "codes": control["codes"],
        "max_abs_difference": control["max_abs_difference"],
        "mean_abs_difference": control["mean_abs_difference"],
        "pearson": control["pearson"],
    }, indent=2))


if __name__ == "__main__":
    main()
