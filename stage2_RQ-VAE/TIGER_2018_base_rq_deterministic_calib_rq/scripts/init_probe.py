"""Issue #975: hash model initialisation and the first shuffled batch (no training)."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("GENREC_SINGLE_GPU", "1")
TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402
import train_rqvae as T  # noqa: E402
from model import RQVAE  # noqa: E402


def hash_state(model) -> str:
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode())
        h.update(tensor.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def main() -> int:
    T.set_seed(T.SEED)
    embeddings = T.maybe_apply_pca(T.load_embeddings(T.EMBEDDING_FILE), T.PCA_DIM, T.SEED)
    frame = pd.read_parquet(T.TRAIN_FILE)
    train_ids = np.unique(frame["target"].to_numpy(dtype=np.int64))
    all_embeddings = torch.from_numpy(embeddings)
    train_embeddings = all_embeddings[torch.from_numpy(train_ids)]
    config = T._tokenizer_config()
    model = RQVAE(config, in_dim=embeddings.shape[1], distance=T.DISTANCE)
    if T.XAVIER_INIT:
        T.initialize_tiger_weights(model)
    generator = torch.Generator(device="cpu").manual_seed(T.SEED)
    loader = DataLoader(TensorDataset(train_embeddings), batch_size=T.SINGLE_CARD_BATCH,
                        shuffle=True, generator=generator, num_workers=0)
    first = next(iter(loader))[0]
    print(json.dumps({
        "state_dict_sha256": hash_state(model),
        "first_batch_sha256": hashlib.sha256(first.numpy().tobytes()).hexdigest(),
        "first_batch_shape": list(first.shape),
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
