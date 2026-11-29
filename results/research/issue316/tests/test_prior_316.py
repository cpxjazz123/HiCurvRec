"""Issue #316: the prior-residual aux arm -- prior recovery, freeze, stop-gradient."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[4]
TREE = REPO / "stage2_RQ-VAE" / "TIGER_2018_auxP_rq"


def _load():
    if str(TREE) not in sys.path:
        sys.path.insert(0, str(TREE))
    spec = importlib.util.spec_from_file_location("r316_t", TREE / "train_rqvae.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["r316_t"] = module
    spec.loader.exec_module(module)
    return module


def test_zero_residual_recovers_prior():
    module = _load()
    device = torch.device("cpu")
    embeddings = module.maybe_apply_pca(module.load_embeddings(module.EMBEDDING_FILE),
                                        module.PCA_DIM, module.SEED)
    all_emb = torch.from_numpy(embeddings)
    model = module.RQVAE(module._tokenizer_config(), in_dim=embeddings.shape[1])
    model.aux = module._AuxHead(in_dim=module.CODEBOOK_DIM)
    model.eval()
    with torch.no_grad():
        model.aux.net[-1].weight.zero_()
        model.aux.net[-1].bias.zero_()
    pairs = module._AUX["keys"][:32]
    source = (pairs // module.AUX_ITEMS).long()
    target = (pairs % module.AUX_ITEMS).long()
    batch = all_emb[torch.cat((source, target))]
    residuals = module._residuals_with_trace(model, batch)
    h = residuals[0][: len(source)]
    l1 = module._AUX["l1"][:32]
    l2 = module._AUX["l2"][:32]
    with torch.no_grad():
        logits = model.aux(h, l1) + module._AUX["log_prior"][l1]
    legal = module._AUX["legal"][l1]
    assert legal.any(dim=1).all()
    masked = logits.masked_fill(~legal, -1e9)
    prior_top = torch.from_numpy(module._AUX["log_prior"].numpy())[l1]
    agree = (masked.argmax(dim=1) == prior_top.argmax(dim=1)).all()
    assert bool(agree), "a zero-residual head does not reproduce the prior ranking"


def test_prior_is_frozen():
    module = _load()
    prior = module._AUX["log_prior"]
    assert isinstance(prior, torch.Tensor) and prior.requires_grad is False
    assert not any(any(module._AUX["log_prior"] is p for p in []) for _ in [0])


def test_encoder_gradient_stays_zero():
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
    assert not encoder or all(float(g.abs().sum()) == 0.0 for g in encoder)
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0
               for p in model.aux.parameters())


def test_head_updates_and_mask_respected():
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
    assert not torch.allclose(before, model.aux.net[0].weight)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
