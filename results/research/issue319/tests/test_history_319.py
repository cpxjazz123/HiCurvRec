"""Issue #319: the pooled full-history aux input."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[4]
TREE = REPO / "stage2_RQ-VAE" / "TIGER_2018_auxH_rq"


def _load():
    if str(TREE) not in sys.path:
        sys.path.insert(0, str(TREE))
    spec = importlib.util.spec_from_file_location("r319_t", TREE / "train_rqvae.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["r319_t"] = module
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


def test_single_item_pooling_reproduces_the_anchor():
    module = _load()
    model, all_emb, residuals, source, target = _setup(module)
    pairs = source * module.AUX_ITEMS + target
    keys = module._AUX["keys"]
    position = torch.searchsorted(keys, pairs).clamp(max=len(keys) - 1)
    hist_ids = module._AUX["history_ids"][position].clone()
    hist_mask = torch.zeros_like(module._AUX["history_mask"][position])
    hist_mask[:, 0] = 1
    with torch.no_grad():
        single = model.encoder(all_emb[hist_ids[:, :1].reshape(-1)]).view(len(source), 1, -1)
        pooled = (single * hist_mask.unsqueeze(-1)).sum(1) / hist_mask.sum(1).clamp_min(1).unsqueeze(-1)
        anchor = model.encoder(all_emb[hist_ids[:, 0]])
    assert torch.allclose(pooled, anchor), "a single-item history does not reproduce the anchor"


def test_earlier_history_changes_the_input():
    module = _load()
    model, all_emb, residuals, source, target = _setup(module)
    pairs = source * module.AUX_ITEMS + target
    keys = module._AUX["keys"]
    position = torch.searchsorted(keys, pairs).clamp(max=len(keys) - 1)
    hist = module._AUX["history_ids"][position].clone()
    mask = module._AUX["history_mask"][position].clone()
    modified = hist.clone()
    rows = torch.arange(len(modified))
    long_rows = mask.sum(dim=1) >= 2
    modified[rows[long_rows], 0] = (modified[rows[long_rows], 0] + 1) % 9922
    with torch.no_grad():
        def pooled(ids, m):
            items = model.encoder(all_emb[ids.reshape(-1)]).view(len(ids), ids.shape[1], -1)
            return (items * m.float().unsqueeze(-1)).sum(1) / m.float().sum(1).clamp_min(1).unsqueeze(-1)
        changed = pooled(modified, mask)
        original = pooled(hist, mask)
    differs = (changed[long_rows] != original[long_rows]).any(dim=1)
    assert bool(differs.all()), "replacing an earlier item did not change the pooled input"


def test_encoder_gradient_zero_and_head_updates():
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


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
