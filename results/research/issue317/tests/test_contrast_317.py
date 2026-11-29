"""Issue #317: the contrastive aux term — off-switch, donor sensitivity, stop-gradient."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[4]
TREE = REPO / "stage2_RQ-VAE" / "TIGER_2018_auxC2_rq"


def _load():
    if str(TREE) not in sys.path:
        sys.path.insert(0, str(TREE))
    spec = importlib.util.spec_from_file_location("r317_t", TREE / "train_rqvae.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["r317_t"] = module
    spec.loader.exec_module(module)
    return module


def _setup(module):
    device = torch.device("cpu")
    embeddings = module.maybe_apply_pca(module.load_embeddings(module.EMBEDDING_FILE),
                                        module.PCA_DIM, module.SEED)
    all_emb = torch.from_numpy(embeddings)
    model = module.RQVAE(module._tokenizer_config(), in_dim=embeddings.shape[1])
    model.aux = module._AuxHead(in_dim=module.CODEBOOK_DIM)
    model.eval()
    matched = module._AUX["donor_anchor"] >= 0
    pairs = module._AUX["keys"][matched][:16]
    source = (pairs // module.AUX_ITEMS).long()
    target = (pairs % module.AUX_ITEMS).long()
    batch = all_emb[torch.cat((source, target))]
    residuals = module._residuals_with_trace(model, batch)
    return model, all_emb, residuals, source, target


def test_contrast_off_matches_ce_only():
    module = _load()
    model, all_emb, residuals, source, target = _setup(module)
    saved = module.AUX_LAMBDA_C
    try:
        module.AUX_LAMBDA_C = 0.0
        with torch.no_grad():
            off = module.aux_l2_branch(residuals[0][: len(source)], source, target, model.aux,
                                       model.encoder, all_emb)
            keys = (source * module.AUX_ITEMS + target).to(torch.int64)
            position = torch.searchsorted(module._AUX["keys"], keys).clamp(
                max=len(module._AUX["keys"]) - 1)
            found = module._AUX["keys"][position] == keys
            rows = torch.nonzero(found, as_tuple=False).flatten()
            l1 = module._AUX["l1"][position[rows]]
            l2 = module._AUX["l2"][position[rows]]
            weights = module._AUX["w"][position[rows]]
            logits = model.aux(residuals[0][: len(source)][rows], l1) + module._AUX["log_prior"][l1]
            legal = module._AUX["legal"][l1]
            logits = logits.masked_fill(~legal, -1e9)
            ce = torch.nn.functional.cross_entropy(logits, l2, reduction="none")
            manual = (weights * ce).sum() / weights.sum().clamp_min(1e-8)
    finally:
        module.AUX_LAMBDA_C = saved
    assert torch.allclose(off, manual), "the contrast-off path does not reproduce the CE term"


def test_donor_permutation_changes_the_loss():
    module = _load()
    model, all_emb, residuals, source, target = _setup(module)
    with torch.no_grad():
        first = module.aux_l2_branch(residuals[0][: len(source)], source, target, model.aux,
                                     model.encoder, all_emb)
        saved = module._AUX["donor_anchor"].clone()
        module._AUX["donor_anchor"] = torch.full_like(saved, -1)
        second = module.aux_l2_branch(residuals[0][: len(source)], source, target, model.aux,
                                      model.encoder, all_emb)
        module._AUX["donor_anchor"] = saved
    assert not torch.allclose(first, second), "disabling the donors did not change the loss"


def test_encoder_gradient_zero_with_contrast():
    module = _load()
    model, all_emb, residuals, source, target = _setup(module)
    loss = module.aux_l2_branch(residuals[0][: len(source)], source, target, model.aux,
                                model.encoder, all_emb)
    model.zero_grad(set_to_none=True)
    loss.backward()
    encoder = [p.grad for p in model.encoder.parameters() if p.grad is not None]
    assert not encoder or all(float(g.abs().sum()) == 0.0 for g in encoder)
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0
               for p in model.aux.parameters())


def test_head_updates_with_contrast():
    module = _load()
    model, all_emb, residuals, source, target = _setup(module)
    optimizer = torch.optim.AdamW(model.aux.parameters(), lr=1e-3)
    before = model.aux.net[0].weight.detach().clone()
    loss = module.aux_l2_branch(residuals[0][: len(source)], source, target, model.aux,
                                model.encoder, all_emb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    assert not torch.allclose(before, model.aux.net[0].weight)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
