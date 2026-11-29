"""Issue #314: the stop-gradient ablation isolates the encoder from the aux gradient."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[4]
TREE = REPO / "stage2_RQ-VAE" / "TIGER_2018_auxS_rq"


def _load():
    if str(TREE) not in sys.path:
        sys.path.insert(0, str(TREE))
    spec = importlib.util.spec_from_file_location("r314_t", TREE / "train_rqvae.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["r314_t"] = module
    spec.loader.exec_module(module)
    return module


def test_aux_gradient_does_not_reach_encoder_or_codebook():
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
    model.zero_grad(set_to_none=True)
    loss.backward()
    encoder = [p.grad for p in model.encoder.parameters() if p.grad is not None]
    assert not encoder or all(float(g.abs().sum()) == 0.0 for g in encoder), \
        "the aux gradient reached the encoder despite the stop-gradient"
    codebook = [p.grad for p in model.rq.parameters() if p.grad is not None]
    assert not codebook or all(float(g.abs().sum()) == 0.0 for g in codebook), \
        "the aux gradient reached the codebook"
    head_grads = [p.grad for p in model.aux.parameters() if p.grad is not None]
    assert head_grads and any(float(g.abs().sum()) > 0 for g in head_grads), \
        "the auxiliary head did not receive a gradient"


def test_head_updates_under_stop_gradient():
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
    optimizer = torch.optim.AdamW(model.aux.parameters(), lr=1e-3)
    before = model.aux.net[0].weight.detach().clone()
    residuals = module._residuals_with_trace(model, batch)
    loss = module.aux_l2_branch(residuals[0][: len(source)], source, target, model.aux)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    assert not torch.allclose(before, model.aux.net[0].weight), "the head did not update"


def test_native_path_still_backpropagates():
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
    behavior = module.behavior_contrastive_loss(residuals, source, target)
    aux = module.aux_l2_branch(residuals[0][: len(source)], source, target, model.aux)
    model.zero_grad(set_to_none=True)
    (0.2 * behavior + module._AUX_LAMBDA * aux).backward()
    encoder = [p.grad for p in model.encoder.parameters() if p.grad is not None]
    assert encoder and any(float(g.abs().sum()) > 0 for g in encoder), \
        "the native path lost its encoder gradient"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
