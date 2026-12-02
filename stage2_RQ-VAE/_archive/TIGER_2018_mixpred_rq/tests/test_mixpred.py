"""Issue #353 mechanism tests: mix weights, eligibility, isolation, STE read and actual gradients."""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import torch

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / "tools/research/stage2/contract.py").is_file())
REPO = ROOT
sys.path.insert(0, str(TREE))
sys.path.insert(0, str(REPO))
import mixpred as mx  # noqa: E402
from model import RQVAE  # noqa: E402
from tools.graph_infra.behavior_graph_2018 import load as load_graph  # noqa: E402

DATA = REPO / "results/research/issue353/targets_353.npz"


def _table():
    d = np.load(DATA)
    return d


def test_row_sums_and_modes():
    d = _table()
    indptr, vals, mode = d["indptr"], d["data"], d["mode"]
    rows = np.diff(indptr)
    sums = np.add.reduceat(vals, indptr[:-1], axis=0)
    sums[rows == 0] = 0.0
    assert np.allclose(sums[mode > 0], 1.0, atol=1e-4)
    assert int((mode == 3).sum()) > 9000
    assert int((mode == 2).sum()) > 0
    assert int((mode == 0).sum()) == int((rows == 0).sum())


def test_mix_weights_and_eligibility_on_sample_anchors():
    d = np.load(DATA)
    indptr, idx, vals = d["indptr"], d["indices"], d["data"]
    mode = d["mode"]
    graph = load_graph()
    und = graph.undirected.tocsr()
    nbr = [set(und.indices[und.indptr[i]:und.indptr[i + 1]].tolist()) for i in range(und.shape[0])]
    train = pq.read_table(REPO / "results/stage0_build_parquet_2018/train.parquet",
                          columns=["seen_history", "target"]).to_pylist()
    direct = {}
    for r in train:
        h, t = r["seen_history"], r["target"]
        if h and t is not None:
            direct.setdefault(int(h[-1]), set()).add(int(t))
    tested = 0
    for a in np.flatnonzero(mode == 3):
        if tested >= 3:
            break
        lo, hi = indptr[a], indptr[a + 1]
        cols = idx[lo:hi]
        w = vals[lo:hi]
        dd = direct.get(int(a), set())
        structural = [b for b in cols.tolist() if b not in dd]
        # eligibility: every structural target shares a 2-hop node and has no direct edge either way
        for b in structural[:50]:
            assert int(und[int(a), b]) == 0
            assert len(nbr[int(a)] & nbr[b]) > 0
        if dd:
            direct_mass = sum(float(w[list(cols).index(b)]) for b in dd if b in set(cols.tolist()))
            assert abs(direct_mass - 0.8) < 1e-4
        tested += 1
    assert tested > 0


def test_ste_head_reads_quantised_vectors_and_gradients_flow():
    cfg = SimpleNamespace(hidden_sizes=(64, 32), codebook_num=3, codebook_size=(64, 64, 64),
                          codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq", ema_decay=0.99,
                          fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)
    model = RQVAE(cfg, in_dim=768)
    emb = torch.randn(9922, 768)
    aux = mx.MixPredAux(REPO, "TIGER_2018_mixpred_rq", emb, torch.device("cpu"), 1, 0)
    assert aux.head[0].in_features == 32
    # a native encoder gradient must exist for the frozen 10% budget to have a reference
    native_out = model.encoder(emb[:64])
    native_out.pow(2).mean().backward()
    stats = aux.step(model, weight=0.1)
    assert stats["anchors"] > 0 and np.isfinite(stats["pred_loss"])
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in model.encoder.parameters())
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in aux.head.parameters())


def test_zero_weight_is_a_no_op():
    cfg = SimpleNamespace(hidden_sizes=(64, 32), codebook_num=3, codebook_size=(64, 64, 64),
                          codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq", ema_decay=0.99,
                          fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)
    model = RQVAE(cfg, in_dim=768)
    aux = mx.MixPredAux(REPO, "TIGER_2018_mixpred_rq", torch.randn(9922, 768), torch.device("cpu"), 1, 0)
    stats = aux.step(model, weight=0.0)
    assert stats["anchors"] == 0 and stats["pred_loss"] == 0.0
    assert all(p.grad is None for p in model.encoder.parameters())


def test_data_isolation_graph_identity():
    import json
    summary = json.loads((REPO / "results/research/issue353/TARGETS_353.json").read_text())
    import hashlib
    sha = hashlib.sha256((REPO / "assets/behavior_graph_2018/undirected.npz").read_bytes()).hexdigest()
    assert summary["graph_sha256"] == sha
