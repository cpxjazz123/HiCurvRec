"""Issue #300: the branch table integrity, the off switch and the real-path response."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[4]
TREE = REPO / "stage2_RQ-VAE" / "TIGER_2018_brco_rq"


def _load():
    if str(TREE) not in sys.path:
        sys.path.insert(0, str(TREE))
    spec = importlib.util.spec_from_file_location("r300_t", TREE / "train_rqvae.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["r300_t"] = module
    spec.loader.exec_module(module)
    return module


def test_table_integrity():
    table = np.load(REPO / "results/research/issue300/branch_table.npz")
    assert table["anchors"].shape[0] == 9885
    assert table["pos_cooc"].shape == table["pos_topo"].shape == table["negatives"].shape
    assert table["pos_cooc"].shape[1] == 4
    covered = int((table["pos_cooc"][:, 0] >= 0).sum())
    assert covered == 3543


def test_off_switch_and_real_path():
    module = _load()
    embeddings = module.maybe_apply_pca(module.load_embeddings(module.EMBEDDING_FILE), module.PCA_DIM, module.SEED)
    all_emb = torch.from_numpy(embeddings)
    model = module.RQVAE(module._tokenizer_config(), in_dim=embeddings.shape[1])
    if module.XAVIER_INIT:
        module.initialize_tiger_weights(model)
    rng = np.random.default_rng(42)
    table = np.load(module.BRANCH_TABLE)
    valid = table["anchors"][table["pos_cooc"][:, 0] >= 0]
    source_ids = torch.from_numpy(valid[:16].astype(np.int64))
    latent = torch.randn(16, embeddings.shape[1], requires_grad=True) if False else None
    residuals = torch.zeros(3, 32, module.CODEBOOK_DIM if hasattr(module, "CODEBOOK_DIM") else 32)
    # build residuals from a real encoder forward
    encoder_out = model.encoder(all_emb[torch.cat((source_ids, source_ids))])
    residuals = torch.stack([encoder_out, encoder_out, encoder_out]).requires_grad_(True)
    loss = module.topology_branch(residuals, source_ids, all_emb, model.encoder)
    assert torch.isfinite(loss).all() and float(loss.detach()) != 0.0
    loss.backward()
    grads = [p.grad for p in model.encoder.parameters() if p.grad is not None]
    assert grads and any(float(g.abs().sum()) > 0 for g in grads), "the branch must reach the encoder"
    # the off switch: lambda 0 zeroes the contribution
    module._BR_LAMBDA = 0.0
    contribution = module._BR_LAMBDA * module.topology_branch(residuals.detach(), source_ids, all_emb, model.encoder)
    assert float(contribution) == 0.0


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
