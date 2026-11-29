"""Issue #296: off switch, movement formula and L2/L3 invariance for the L1 curvature init."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[4]
TREE = REPO / "stage2_RQ-VAE" / "TIGER_2018_initc_rq"
OFF_TREE = REPO / "stage2_RQ-VAE" / "baseline" / "TIGER_2018_beh_rq"


def _load(tree: Path, name: str):
    if str(tree) not in sys.path:
        sys.path.insert(0, str(tree))
    spec = importlib.util.spec_from_file_location(name, tree / "train_rqvae.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _model(module, seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    embeddings = module.maybe_apply_pca(module.load_embeddings(module.EMBEDDING_FILE), module.PCA_DIM, module.SEED)
    model = module.RQVAE(module._tokenizer_config(), in_dim=embeddings.shape[1])
    if module.XAVIER_INIT:
        module.initialize_tiger_weights(model)
    model.init_codebook(torch.from_numpy(embeddings))
    return module, model, torch.from_numpy(embeddings)


def test_off_switch_keeps_the_native_init():
    module = _load(TREE, "r296_off")
    module.INIT_SIGNAL = "none"
    _, model, all_emb = _model(module)
    before = [layer.get_code_embs().clone() for layer in model.rq.vq_layers]
    frame = np.zeros((2, 2), dtype=np.int64)
    result = module.curvature_init_l1(model, all_emb, torch.from_numpy(frame))
    assert result["applied"] is False
    for layer, snapshot in zip(model.rq.vq_layers, before):
        assert torch.equal(layer.get_code_embs(), snapshot)


def test_movement_and_l2_l3_invariance():
    module = _load(TREE, "r296_on")
    _, model, all_emb = _model(module)
    table = np.load(module.INIT_PAIRS)
    order = np.argsort(table["key"], kind="stable")
    keys = table["key"][order]
    upper = np.array([(int(k) // 9922, int(k) % 9922) for k in keys[:5000]])
    pair_tensor = torch.from_numpy(np.concatenate([upper, upper[:, ::-1]])).to(torch.int64)
    l1_before = model.rq.vq_layers[0].get_code_embs().clone()
    l2_before = [layer.get_code_embs().clone() for layer in model.rq.vq_layers[1:]]
    result = module.curvature_init_l1(model, all_emb, pair_tensor)
    assert result["applied"] is True
    assert result["moved_codes"] + result["kept_codes"] == model.rq.vq_layers[0].n_embed
    assert result["moved_codes"] > 0
    changed = not torch.equal(model.rq.vq_layers[0].get_code_embs(), l1_before)
    assert changed
    for layer, snapshot in zip(model.rq.vq_layers[1:], l2_before):
        assert torch.equal(layer.get_code_embs(), snapshot), "L2/L3 must stay at the native init"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
