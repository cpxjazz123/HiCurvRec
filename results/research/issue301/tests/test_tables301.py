"""Issue #301: the C/D/E table integrity and the branch's real path on the hard-negative tree."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[4]
TREES = {
    "C": REPO / "stage2_RQ-VAE" / "TIGER_2018_brC_rq",
    "D": REPO / "stage2_RQ-VAE" / "TIGER_2018_brD_rq",
    "E": REPO / "stage2_RQ-VAE" / "TIGER_2018_brE_rq",
}


def _load(tree: Path, name: str):
    if str(tree) not in sys.path:
        sys.path.insert(0, str(tree))
    spec = importlib.util.spec_from_file_location(name, tree / "train_rqvae.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_table_integrity():
    table = np.load(REPO / "results/research/issue301/branch_table301.npz")
    assert table["anchors"].shape[0] == 9885
    for column in ("pos_cooc", "pos_recency", "pos_cover", "negatives", "negatives_hard"):
        assert table[column].shape[1] == 4
    b = int((table["pos_cooc"][:, 0] >= 0).sum())
    d = int((table["pos_cover"][:, 0] >= 0).sum())
    assert b == 3543, b
    assert d == 3543 + 6320, d


def test_branch_real_path_on_hard_negatives():
    module = _load(TREES["E"], "r301_t")
    embeddings = module.maybe_apply_pca(module.load_embeddings(module.EMBEDDING_FILE), module.PCA_DIM, module.SEED)
    all_emb = torch.from_numpy(embeddings)
    model = module.RQVAE(module._tokenizer_config(), in_dim=embeddings.shape[1])
    if module.XAVIER_INIT:
        module.initialize_tiger_weights(model)
    table = np.load(module.BRANCH_TABLE)
    valid = table["anchors"][(table["pos_cooc"][:, 0] >= 0) & (table["negatives_hard"][:, 0] >= 0)]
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
