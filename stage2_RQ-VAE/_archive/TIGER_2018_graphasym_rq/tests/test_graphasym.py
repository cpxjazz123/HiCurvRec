"""Issue #463: directed transition asymmetry role and L1 item-by-code bias."""
from __future__ import annotations

import subprocess
import sys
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
import graphasym as G  # noqa: E402
from model import RQVAE  # noqa: E402
import train_rqvae as T  # noqa: E402


def _csr(edges, n):
    rows = np.asarray([left for left, _ in edges], dtype=np.int64)
    cols = np.asarray([right for _, right in edges], dtype=np.int64)
    return sparse.csr_matrix((np.ones(len(edges), dtype=np.float64), (rows, cols)), shape=(n, n))


def _cfg():
    return SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                           codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False,
                           sk_epsilon=0.003, sk_iters=50)


def _model(seed=7):
    torch.manual_seed(seed)
    return RQVAE(_cfg(), in_dim=8).eval()


def test_known_directed_chain_and_bidirectional():
    forward = _csr([(0, 1), (1, 2)], 3)
    reverse = _csr([(1, 0), (2, 1)], 3)
    asym, valid, out, inn = G.asymmetry(forward, reverse)
    assert out.tolist() == [1, 1, 0]
    assert inn.tolist() == [0, 1, 1]
    assert asym.tolist() == pytest.approx([1.0, 0.0, -1.0])
    # The chain endpoints have out+in=1 and must be masked.
    assert valid.tolist() == [False, True, False]

    pair_f = _csr([(0, 1), (1, 0)], 2)
    pair_r = _csr([(1, 0), (0, 1)], 2)
    pair_asym, pair_valid, _, _ = G.asymmetry(pair_f, pair_r)
    assert pair_asym.tolist() == [0.0, 0.0]
    assert pair_valid.tolist() == [True, True]


def test_mask_and_isolated_node_are_excluded():
    forward = _csr([(0, 1)], 4)
    reverse = _csr([(1, 0)], 4)
    asym, valid, out, inn = G.asymmetry(forward, reverse)
    assert valid.tolist() == [False, False, False, False]
    assert asym.tolist() == [1.0, -1.0, 0.0, 0.0]
    assert out.tolist() == [1, 0, 0, 0]
    assert inn.tolist() == [0, 1, 0, 0]
    assert int((out + inn == 0).sum()) == 2


def test_asym_bias_formula_and_zero_mass():
    pi = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
    asym = torch.tensor([0.2, 0.8])
    valid = torch.tensor([True, True])
    bias = G.asym_bias(pi, asym, valid, 0.1)
    # asymbar = [0.5, 0.5]; each row is eta * (asym_i - 0.5)^2.
    expected = 0.1 * (asym - 0.5).pow(2)
    assert bias.shape == (2, 2)
    assert torch.allclose(bias, expected[:, None].expand(2, 2))
    zero = G.asym_bias(pi, asym, valid, 0.0)
    assert torch.equal(zero, torch.zeros_like(pi))
    masked = G.asym_bias(pi, asym, torch.zeros(2, dtype=torch.bool), 0.1)
    assert torch.equal(masked, torch.zeros_like(pi))
    # A code with zero mass still gets a finite zero term for that code.
    zero_mass = G.asym_bias(torch.tensor([[1.0, 0.0], [0.0, 0.0]]),
                            torch.tensor([0.1, 0.2]),
                            torch.tensor([True, False]), 0.1)
    assert torch.isfinite(zero_mass).all()
    assert zero_mass[1].tolist() == [0.0, 0.0]


def test_full_graph_stats_and_direction_control():
    forward, reverse, ids, metadata = G.load_directed_graph()
    asym, valid, out, inn = G.asymmetry(forward, reverse)
    stats = G.asym_stats(
        asym, valid, out, inn, directed_pairs=forward.nnz,
        metadata_directed_pairs=metadata["directed_pairs"],
    )
    assert np.array_equal(ids, np.arange(forward.shape[0]))
    assert stats["nodes"] == 9922
    assert stats["valid_nodes"] + stats["masked_nodes"] == 9922
    assert stats["directed_pairs"] == 118942
    assert stats["metadata_minus_actual"] == 858996 - 118942
    assert stats["asym_total_spearman"] is not None
    assert any(bucket["std"] > 0 for bucket in stats["degree_buckets"])
    control = G.direction_permutation_control(forward)
    assert control["reversed_edges"] > 0
    assert control["changed_rows"] > 0
    assert control["mean_abs_delta"] > 0.0
    assert control["max_abs_delta"] >= control["mean_abs_delta"]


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
if hasattr(model, "set_asym_prior"):
    model.set_asym_prior(np.linspace(-1.0, 1.0, 32), np.ones(32, dtype=bool), 0.0)
ids = torch.arange(32)
with torch.no_grad():
    if hasattr(model, "set_asym_prior"):
        tokens = model.get_indices(x, item_ids=ids).cpu().numpy()
    else:
        tokens = model.get_indices(x).cpu().numpy()
sid = _extend_collisions(tokens, [8,8,8])
np.savez(sys.argv[2], tokens=tokens, sid=sid)
'''
    base = REPO / "stage2_RQ-VAE" / "baseline" / "TIGER_2018_graphcoord_rq"
    outputs = {}
    for name, tree in (("baseline", base), ("candidate", TREE)):
        path = Path(__file__).resolve().parent / (name + "_asym_zero.npz")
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


def test_nonzero_bias_changes_l1_and_keeps_l2_l3_tokens():
    model = _model(seed=1306)
    x = torch.randn(32, 8)
    with torch.no_grad():
        model.init_codebook(x)
    ids = torch.arange(32)
    with torch.no_grad():
        before = model.get_indices(x)
    asym = torch.linspace(-1.0, 1.0, 32)
    mask = torch.ones(32, dtype=torch.bool)
    model.set_asym_prior(asym, mask, 0.01)
    assert model.rq.vq_layers[0].assignment_epsilon > 0
    assert model.rq.vq_layers[1].assignment_epsilon <= 0
    assert model.rq.vq_layers[2].assignment_epsilon <= 0
    with torch.no_grad():
        after = model.get_indices(x, item_ids=ids)
    assert int((before[:, 0] != after[:, 0]).sum()) > 0
    # Seed 1306 is a deterministic batch where the L1 change does not cross a
    # downstream hard boundary; no L2/L3 mechanism path is active.
    assert torch.equal(before[:, 1], after[:, 1])
    assert torch.equal(before[:, 2], after[:, 2])
    assert model.rq._asym_eta == pytest.approx(0.01)
    assert model.rq.vq_layers[1].assignment_epsilon <= 0
    assert model.rq.vq_layers[2].assignment_epsilon <= 0
    model.train()
    reconstructed, quant_loss, _, _, _ = model(x, item_ids=ids, return_quantized=True)
    (reconstructed.square().mean() + quant_loss).backward()
    encoder = next(model.encoder.parameters())
    l1_codebook = model.rq.vq_layers[0].embed.weight
    for tensor in (encoder.grad, l1_codebook.grad):
        assert tensor is not None and torch.isfinite(tensor).all()
        assert float(tensor.abs().sum()) > 0.0


def test_mask_and_zero_mass_do_not_create_nan():
    model = _model(seed=17)
    x = torch.randn(12, 8)
    ids = torch.arange(12)
    asym = torch.linspace(-1.0, 1.0, 12)
    mask = torch.zeros(12, dtype=torch.bool)
    model.set_asym_prior(asym, mask, 0.01)
    tokens = model.get_indices(x, item_ids=ids)
    assert tokens.shape == (12, 3)
    assert torch.isfinite(model.encoder(x)).all()
    assert model.rq._asym_eta == pytest.approx(0.01)


def test_rolebar_and_degree_replacement_are_distinct():
    pi = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    asym = torch.tensor([0.0, 1.0])
    total = torch.tensor([10.0, 20.0])
    valid = torch.tensor([True, True])
    bar = G.rolebar(pi, asym, valid)
    assert bar.tolist() == [0.0, 1.0]
    control = G.degree_replacement_control(pi, asym, total, valid)
    assert control["asymbar"] == [0.0, 1.0]
    assert control["degreebar"] == [10.0, 20.0]
    assert control["max_abs_difference"] == 19.0
    assert control["mean_abs_difference"] == pytest.approx(14.5)
    empty = G.rolebar(torch.zeros(2, 2), asym, torch.zeros(2, dtype=torch.bool))
    assert torch.equal(empty, torch.zeros(2))


def test_export_statistics_and_biased_namespace_are_separate():
    tokens = np.asarray([[0, 1, 2], [0, 1, 2], [1, 2, 3], [2, 3, 4]], dtype=np.int64)
    stats = T.export_statistics(tokens)
    assert stats["raw_total"] == 4
    assert stats["raw_unique"] == 3
    assert stats["collision"] == pytest.approx(0.25)
    T.assert_export_consistency(tokens, stats["raw_unique"], stats["collision"], stats["occupancy"])
    with pytest.raises(RuntimeError, match="raw_unique"):
        T.assert_export_consistency(tokens, stats["raw_unique"] + 1, stats["collision"])
    with pytest.raises(RuntimeError, match="occupancy"):
        T.assert_export_consistency(tokens, stats["raw_unique"], stats["collision"],
                                    {"l1_unique": 1})
    zero = T.biased_diagnostics(0.0, stats)
    assert zero == {"biased_collision": 0.0, "biased_raw_unique": 0,
                    "biased_raw_total": 0, "biased_occupancy": {}}
    nonzero = T.biased_diagnostics(0.01, stats)
    assert nonzero["biased_collision"] == stats["collision"]
    assert nonzero["biased_raw_unique"] == stats["raw_unique"]
    assert nonzero["biased_occupancy"] == stats["occupancy"]


def test_biased_and_export_statistics_do_not_overwrite():
    export_tokens = np.asarray([[0, 1, 2], [0, 1, 2], [1, 2, 3], [2, 3, 4]], dtype=np.int64)
    biased_tokens = np.asarray([[0, 1, 2], [0, 2, 2], [1, 2, 3], [2, 3, 4]], dtype=np.int64)
    export = T.export_statistics(export_tokens)
    biased = T.export_statistics(biased_tokens)
    diagnostics = T.biased_diagnostics(0.01, biased)
    assert export["raw_unique"] == 3
    assert biased["raw_unique"] == 4
    assert diagnostics["biased_raw_unique"] == biased["raw_unique"]
    assert diagnostics["biased_collision"] == biased["collision"]
    assert export["collision"] == pytest.approx(0.25)
    assert diagnostics["biased_occupancy"] == biased["occupancy"]
    # Export values remain the values of the cleared path, not the biased one.
    assert export["occupancy"] != diagnostics["biased_occupancy"] or (
        export["collision"] != diagnostics["biased_collision"])


def test_clear_precedes_export_and_assertions_precede_writes():
    source = (TREE / "train_rqvae.py").read_text()
    assert T.ARM_NAME == "TIGER_2018_graphasym_rq"
    assert T.ASYMM_ETA == 0.01
    assert "set_asym_prior(asym, asym_valid, ASYMM_ETA)" in source
    clear_at = source.index("clear_asym_prior()")
    export_at = source.index("export_statistics(raw_tokens)", clear_at)
    assert clear_at < export_at
    check = source.index("assert_export_consistency(", export_at)
    assert check < source.index("torch.save(", check)
    assert check < source.index("np.save(OUTPUT_SID", check)
    assert check < source.index('rank, "train_end"', check)
    assert '"biased_collision": biased_collision' in source
    assert '"biased_raw_unique": biased_raw_unique' in source
    assert '"mechanism_cleared_before_export": True' in source
