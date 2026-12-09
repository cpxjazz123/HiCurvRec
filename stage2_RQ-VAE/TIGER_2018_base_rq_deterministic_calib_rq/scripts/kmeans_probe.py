"""Issue #975: hash the codebook initialisation across processes."""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

os.environ.setdefault("GENREC_SINGLE_GPU", "1")
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import train_rqvae as T  # noqa: E402
from model import RQVAE  # noqa: E402


def main() -> int:
    T.set_seed(T.SEED)
    T._pin_kmeans()
    embeddings = T.maybe_apply_pca(T.load_embeddings(T.EMBEDDING_FILE), T.PCA_DIM, T.SEED)
    frame = pd.read_parquet(T.TRAIN_FILE)
    train_ids = np.unique(frame["target"].to_numpy(dtype=np.int64))
    train_embeddings = torch.from_numpy(embeddings)[torch.from_numpy(train_ids)]
    model = RQVAE(T._tokenizer_config(), in_dim=embeddings.shape[1], distance=T.DISTANCE)
    if T.XAVIER_INIT:
        T.initialize_tiger_weights(model)
    with torch.no_grad():
        model.init_codebook(train_embeddings)
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode())
        h.update(tensor.detach().cpu().numpy().tobytes())
    print(json.dumps({"state_dict_sha256": h.hexdigest(),
                      "kmeans_class": type(__import__("model.layers", fromlist=["KMeans"]).KMeans).__name__}))
    return 0


import json  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
