"""Issue #302: the missed-positive table integrity and the M2 branch real path."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[4]
M2 = REPO / "stage2_RQ-VAE" / "TIGER_2018_brM2_rq"


def _load():
    if str(M2) not in sys.path:
        sys.path.insert(0, str(M2))
    spec = importlib.util.spec_from_file_location("r302_t", M2 / "train_rqvae.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["r302_t"] = module
    spec.loader.exec_module(module)
    return module


def test_table_integrity():
    table = np.load(REPO / "results/research/issue302/branch_table302.npz")
    assert table["anchors"].shape[0] == 9885
    covered = int((table["pos_m1"][:, 0] >= 0).sum())
    assert covered == 7768
    assert int((table["pos_m2"][:, 0] >= 0).sum()) == covered
    assert table["negatives"].shape[1] == 4


def test_branch_real_path():
    module = _load()
    embeddings = module.maybe_apply_pca(module.load_embeddings(module.EMBEDDING_FILE), module.PCA_DIM, module.SEED)
    all_emb = torch.from_numpy(embeddings)
    model = module.RQVAE(module._tokenizer_config(), in_dim=embeddings.shape[1])
    if module.XAVIER_INIT:
        module.initialize_tiger_weights(model)
    table = np.load(module.BRANCH_TABLE)
    valid = table["anchors"][table["pos_m2"][:, 0] >= 0]
    source_ids = torch.from_numpy(valid[:16].astype(np.int64))
    encoder_out = model.encoder(all_emb[torch.cat((source_ids, source_ids))])
    residuals = torch.stack([encoder_out] * 3).requires_grad_(True)
    loss = module.topology_branch(residuals, source_ids, all_emb, model.encoder)
    assert torch.isfinite(loss).all() and float(loss.detach()) != 0.0
    loss.backward()
    grads = [p.grad for p in model.encoder.parameters() if p.grad is not None]
    assert grads and any(float(g.abs().sum()) > 0 for g in grads)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
