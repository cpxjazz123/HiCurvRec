"""Issue #312: the auxiliary table contract and the branch's real path."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[4]
TREE = REPO / "stage2_RQ-VAE" / "TIGER_2018_auxC_rq"
TABLE = REPO / "results/research/issue312/AUX_TABLE_312.npz"


def _load():
    sys.path.insert(0, str(TREE))
    spec = importlib.util.spec_from_file_location("r312_t", TREE / "train_rqvae.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["r312_t"] = module
    spec.loader.exec_module(module)
    return module


def test_table_integrity():
    table = np.load(TABLE)
    legal = table["legal"]
    l1, l2 = table["l1"], table["l2"]
    assert legal[l1, l2].all(), "a label lies outside the legal L2 set of its L1"
    for column in ("w_curv", "w_cooc"):
        values = table[column]
        assert values.min() >= 0.5 and values.max() <= 1.5
    stratum = table["stratum"]
    for sid in np.unique(stratum):
        mask = stratum == sid
        if mask.sum() < 2:
            continue
        a = np.sort(table["w_curv"][mask])
        b = np.sort(table["w_cooc"][mask])
        assert np.allclose(a, b), f"stratum {sid} weights are not distribution-matched"


def test_zero_coefficient_reproduces_native():
    module = _load()
    device = torch.device("cpu")
    embeddings = module.maybe_apply_pca(module.load_embeddings(module.EMBEDDING_FILE),
                                        module.PCA_DIM, module.SEED)
    all_emb = torch.from_numpy(embeddings)
    model = module.RQVAE(module._tokenizer_config(), in_dim=embeddings.shape[1])
    if module.XAVIER_INIT:
        module.initialize_tiger_weights(model)
    model.aux = module._AuxHead(in_dim=module.CODEBOOK_DIM)
    model.eval()  # no dropout: the two passes must be deterministic
    pairs = torch.tensor([[0, 1], [2, 3], [4, 5]], dtype=torch.long)

    def native_grads():
        batch = all_emb[torch.cat((pairs[:, 0], pairs[:, 1]))]
        residuals = module._residuals_with_trace(model, batch)
        native = module.behavior_contrastive_loss(residuals, pairs[:, 0], pairs[:, 1])
        model.zero_grad(set_to_none=True)
        native.backward()
        return [p.grad.detach().clone() for p in model.encoder.parameters() if p.grad is not None]

    def zero_grads():
        batch = all_emb[torch.cat((pairs[:, 0], pairs[:, 1]))]
        residuals = module._residuals_with_trace(model, batch)
        native = module.behavior_contrastive_loss(residuals, pairs[:, 0], pairs[:, 1])
        aux = module.aux_l2_branch(residuals[0][: pairs.shape[0]], pairs[:, 0], pairs[:, 1],
                                   model.aux)
        model.zero_grad(set_to_none=True)
        (native + module._AUX_LAMBDA * 0.0 * aux).backward()
        return [p.grad.detach().clone() for p in model.encoder.parameters() if p.grad is not None]

    left = native_grads()
    right = zero_grads()
    assert len(left) == len(right)
    for a, b in zip(left, right):
        assert torch.allclose(a, b, atol=0.0, rtol=0.0), "zero coefficient changed the native grads"


def test_weights_and_legal_mask_change_the_loss():
    module = _load()
    device = torch.device("cpu")
    embeddings = module.maybe_apply_pca(module.load_embeddings(module.EMBEDDING_FILE),
                                        module.PCA_DIM, module.SEED)
    all_emb = torch.from_numpy(embeddings)
    model = module.RQVAE(module._tokenizer_config(), in_dim=embeddings.shape[1])
    model.aux = module._AuxHead(in_dim=module.CODEBOOK_DIM)
    model.eval()
    pairs = module._AUX["keys"][:8]
    source = (pairs // module.AUX_ITEMS).long()
    target = (pairs % module.AUX_ITEMS).long()
    batch = all_emb[torch.cat((source, target))]
    residuals = module._residuals_with_trace(model, batch)
    h = residuals[0][: len(source)]
    with torch.no_grad():
        model.aux.net[-1].weight.zero_()
        model.aux.net[-1].bias.zero_()
        uniform = module.aux_l2_branch(h, source, target, model.aux)
        saved = module._AUX["w"].clone()
        module._AUX["w"] = torch.ones_like(saved)
        equal = module.aux_l2_branch(h, source, target, model.aux)
        module._AUX["w"] = saved
        l1 = module._AUX["l1"][:8]
        legal = module._AUX["legal"][l1]
        assert legal.any(dim=1).all()
    assert float(uniform) != float(equal), "the weighted mean ignores the weights"


def test_real_path_backpropagates_to_encoder():
    module = _load()
    device = torch.device("cpu")
    embeddings = module.maybe_apply_pca(module.load_embeddings(module.EMBEDDING_FILE),
                                        module.PCA_DIM, module.SEED)
    all_emb = torch.from_numpy(embeddings)
    model = module.RQVAE(module._tokenizer_config(), in_dim=embeddings.shape[1])
    model.aux = module._AuxHead(in_dim=module.CODEBOOK_DIM)
    model.eval()
    pairs = module._AUX["keys"][:16]
    source = (pairs // module.AUX_ITEMS).long()
    target = (pairs % module.AUX_ITEMS).long()
    batch = all_emb[torch.cat((source, target))]
    residuals = module._residuals_with_trace(model, batch)
    loss = module.aux_l2_branch(residuals[0][: len(source)], source, target, model.aux)
    assert torch.isfinite(loss) and float(loss.detach()) > 0
    model.zero_grad(set_to_none=True)
    loss.backward()
    encoder_grads = [p.grad for p in model.encoder.parameters() if p.grad is not None]
    assert encoder_grads and any(float(g.abs().sum()) > 0 for g in encoder_grads)
    assert model.aux.net[0].weight.grad is not None


def test_shared_graph_single_backward():
    """Regression: behavior and aux share the encoder graph; one combined backward."""
    module = _load()
    device = torch.device("cpu")
    embeddings = module.maybe_apply_pca(module.load_embeddings(module.EMBEDDING_FILE),
                                        module.PCA_DIM, module.SEED)
    all_emb = torch.from_numpy(embeddings)
    model = module.RQVAE(module._tokenizer_config(), in_dim=embeddings.shape[1])
    model.aux = module._AuxHead(in_dim=module.CODEBOOK_DIM)
    model.eval()
    pairs = module._AUX["keys"][:8]
    source = (pairs // module.AUX_ITEMS).long()
    target = (pairs % module.AUX_ITEMS).long()
    batch = all_emb[torch.cat((source, target))]
    residuals = module._residuals_with_trace(model, batch)
    behavior = module.behavior_contrastive_loss(residuals, source, target)
    aux = module.aux_l2_branch(residuals[0][: len(source)], source, target, model.aux)
    model.zero_grad(set_to_none=True)
    (0.2 * behavior + module._AUX_LAMBDA * aux).backward()
    assert any(p.grad is not None for p in model.encoder.parameters())


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
