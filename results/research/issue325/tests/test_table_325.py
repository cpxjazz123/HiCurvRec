"""Issue #325: the curvature-ordered negatives vs the sibS control."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
TABLE = REPO / "results/research/issue325/branch_table325.npz"
TREE = REPO / "stage2_RQ-VAE" / "TIGER_2018_sibK_rq"


def test_table_integrity():
    table = np.load(TABLE)
    assert np.array_equal(table["anchors"], np.unique(table["anchors"]))
    changed = (table["negatives_curv"] != table["negatives_control"]).any(axis=1)
    assert 300 < changed.sum() < 2000, "the curvature table must differ from sibS but share most rows"
    assert table["negatives_curv"].shape == table["negatives_control"].shape


def test_branch_real_path():
    if str(TREE) not in sys.path:
        sys.path.insert(0, str(TREE))
    spec = importlib.util.spec_from_file_location("r325_t", TREE / "train_rqvae.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["r325_t"] = module
    spec.loader.exec_module(module)
    import torch
    embeddings = module.maybe_apply_pca(module.load_embeddings(module.EMBEDDING_FILE),
                                        module.PCA_DIM, module.SEED)
    all_emb = torch.from_numpy(embeddings)
    model = module.RQVAE(module._tokenizer_config(), in_dim=embeddings.shape[1])
    if module.XAVIER_INIT:
        module.initialize_tiger_weights(model)
    table = np.load(module.BRANCH_TABLE)
    valid = table["anchors"][(table["pos"][:, 0] >= 0) & (table["negatives_curv"][:, 0] >= 0)]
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
