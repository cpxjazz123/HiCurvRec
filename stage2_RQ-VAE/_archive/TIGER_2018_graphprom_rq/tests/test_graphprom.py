"""Issue #467: relative prominence target and L3 item×code bias."""
from __future__ import annotations
import subprocess, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from scipy import sparse
import torch

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / "tools/research/stage2/contract.py").is_file())
REPO = ROOT
sys.path.insert(0, str(TREE))
import graphprom as G  # noqa: E402
from model import RQVAE  # noqa: E402
import train_rqvae as T  # noqa: E402

def _csr(edges, n):
    rows, cols = [], []
    for a, b in edges:
        rows.extend((a, b)); cols.extend((b, a))
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))

def _cfg():
    return SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                           codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False,
                           sk_epsilon=0.003, sk_iters=50)

def _model(seed=7):
    torch.manual_seed(seed)
    return RQVAE(_cfg(), in_dim=8).eval()

def test_known_prominence():
    k13 = _csr([(0, 1), (0, 2), (0, 3)], 4)
    prom, valid, deg = G.prominence(k13)
    assert prom[0] == pytest.approx(1.0)
    assert valid.tolist() == [True, False, False, False]
    assert prom[1:].tolist() == [0.0, 0.0, 0.0]
    k4 = _csr([(i, j) for i in range(4) for j in range(i + 1, 4)], 4)
    prom, valid, _ = G.prominence(k4)
    assert np.all(prom == 0.0) and valid.all()
    cycle = _csr([(0, 1), (1, 2), (2, 3), (3, 0)], 4)
    prom, valid, _ = G.prominence(cycle)
    assert np.all(prom == 0.0) and valid.all()
    isolated = _csr([], 3)
    _, valid, _ = G.prominence(isolated)
    assert not valid.any()

def test_full_graph_stats_and_permutation():
    adjacency, ids = G.load_graph()
    prom, valid, degrees = G.prominence(adjacency)
    stats = G.prom_stats(prom, valid, degrees, adjacency)
    assert np.array_equal(ids, np.arange(adjacency.shape[0]))
    assert stats["valid_nodes"] == 9882
    assert stats["masked_nodes"] == 40
    assert stats["isolated_nodes"] == 9
    assert stats["prom_degree_spearman"] is not None
    assert stats["prom_tau_spearman"] is not None
    assert stats["prom_truss_spearman"] is not None
    assert any(bucket["std"] > 0 for bucket in stats["degree_buckets"])
    control = G.degree_label_permutation(adjacency)
    assert control["changed_rows"] > 0
    assert control["mean_abs_delta"] > 0

def test_prom_bias_formula_and_zero_mass():
    pi = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
    prom = torch.tensor([0.2, 0.8])
    valid = torch.tensor([True, True])
    bias = G.prom_bias(pi, prom, valid, 0.1)
    expected = 0.1 * (prom - 0.5).pow(2)
    assert torch.allclose(bias, expected[:, None].expand(2, 2))
    assert torch.equal(G.prom_bias(pi, prom, valid, 0.0), torch.zeros_like(pi))
    masked = G.prom_bias(pi, prom, torch.zeros(2, dtype=torch.bool), 0.1)
    assert torch.equal(masked, torch.zeros_like(pi))
    zero_mass = G.prom_bias(torch.tensor([[1.0, 0.0], [0.0, 0.0]]),
                            torch.tensor([0.1, 0.2]),
                            torch.tensor([True, False]), 0.1)
    assert torch.isfinite(zero_mass).all()
    assert zero_mass[1].tolist() == [0.0, 0.0]

def test_zero_eta_matches_baseline_tokens_and_sid():
    script = r'''
import sys, numpy as np, torch
from types import SimpleNamespace
tree = sys.argv[1]
sys.path.insert(0, tree)
from model import RQVAE
from train_rqvae import _extend_collisions
torch.manual_seed(42)
cfg = SimpleNamespace(hidden_sizes=(8,16), codebook_num=3, codebook_size=(8,8,8),
    codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq", ema_decay=0.99,
    fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)
model = RQVAE(cfg, in_dim=8).eval()
x = torch.randn(32, 8)
model.init_codebook(x)
if hasattr(model, "set_prom_prior"):
    model.set_prom_prior(np.linspace(0.0, 1.0, 32), np.ones(32, dtype=bool), 0.0)
ids = torch.arange(32)
with torch.no_grad():
    if hasattr(model, "set_prom_prior"):
        tokens = model.get_indices(x, item_ids=ids).cpu().numpy()
    else:
        tokens = model.get_indices(x).cpu().numpy()
sid = _extend_collisions(tokens, [8,8,8])
np.savez(sys.argv[2], tokens=tokens, sid=sid)
'''
    base = REPO / "stage2_RQ-VAE" / "baseline" / "TIGER_2018_graphcoord_rq"
    outputs = {}
    for name, tree in (("baseline", base), ("candidate", TREE)):
        path = Path(__file__).resolve().parent / (name + "_prom_zero.npz")
        subprocess.run([sys.executable, "-c", script, str(tree), str(path)], check=True,
                       cwd=str(REPO))
        outputs[name] = path
    try:
        with np.load(outputs["baseline"]) as a, np.load(outputs["candidate"]) as b:
            assert np.array_equal(a["tokens"], b["tokens"])
            assert np.array_equal(a["sid"], b["sid"])
    finally:
        for path in outputs.values():
            path.unlink(missing_ok=True)

def test_nonzero_bias_changes_l3_and_keeps_l1_l2():
    model = _model(seed=0)
    x = torch.randn(32, 8)
    with torch.no_grad():
        model.init_codebook(x)
    ids = torch.arange(32)
    with torch.no_grad():
        before = model.get_indices(x)
    prom = torch.linspace(0.0, 1.0, 32)
    mask = torch.ones(32, dtype=torch.bool)
    model.set_prom_prior(prom, mask, 0.01)
    assert model.rq.vq_layers[2].prom_epsilon > 0
    assert model.rq.vq_layers[0].prom_epsilon <= 0
    assert model.rq.vq_layers[1].prom_epsilon <= 0
    with torch.no_grad():
        after = model.get_indices(x, item_ids=ids)
    assert torch.equal(before[:, 0], after[:, 0])
    assert torch.equal(before[:, 1], after[:, 1])
    assert int((before[:, 2] != after[:, 2]).sum()) > 0
    model.train()
    reconstructed, quant_loss, _, _, _ = model(x, item_ids=ids, return_quantized=True)
    (reconstructed.square().mean() + quant_loss).backward()
    encoder = next(model.encoder.parameters())
    l3_codebook = model.rq.vq_layers[2].embed.weight
    for tensor in (encoder.grad, l3_codebook.grad):
        assert tensor is not None and torch.isfinite(tensor).all()
        assert float(tensor.abs().sum()) > 0.0

def test_mask_and_zero_mass_do_not_create_nan():
    model = _model(seed=17)
    x = torch.randn(12, 8)
    ids = torch.arange(12)
    model.set_prom_prior(torch.linspace(0.0, 1.0, 12),
                         torch.zeros(12, dtype=torch.bool), 0.01)
    tokens = model.get_indices(x, item_ids=ids)
    assert tokens.shape == (12, 3)
    assert torch.isfinite(model.encoder(x)).all()
    assert model.rq._prom_eta == pytest.approx(0.01)

def test_export_statistics_and_biased_namespace():
    export_tokens = np.asarray([[0, 1, 2], [0, 1, 2], [1, 2, 3], [2, 3, 4]], dtype=np.int64)
    biased_tokens = np.asarray([[0, 1, 2], [0, 2, 2], [1, 2, 3], [2, 3, 4]], dtype=np.int64)
    export = T.export_statistics(export_tokens)
    biased = T.export_statistics(biased_tokens)
    diagnostics = T.biased_diagnostics(0.01, biased)
    assert diagnostics["biased_raw_unique"] == biased["raw_unique"]
    assert diagnostics["biased_collision"] == biased["collision"]
    T.assert_export_consistency(export_tokens, export["raw_unique"], export["collision"],
                                export["occupancy"])
    with pytest.raises(RuntimeError, match="raw_unique"):
        T.assert_export_consistency(export_tokens, export["raw_unique"] + 1,
                                    export["collision"])

def test_trainer_wiring_and_constants():
    source = (TREE / "train_rqvae.py").read_text()
    assert T.ARM_NAME == "TIGER_2018_graphprom_rq"
    assert T.PROM_ETA == 0.01
    assert "set_prom_prior(prom, prom_valid, PROM_ETA)" in source
    assert "clear_prom_prior()" in source
    assert "prom_digest" in source
    assert '"biased_collision": biased_collision' in source
    assert '"mechanism_cleared_before_export": True' in source
    clear_at = source.index("clear_prom_prior()")
    assert clear_at < source.index("export_statistics(raw_tokens)", clear_at)
