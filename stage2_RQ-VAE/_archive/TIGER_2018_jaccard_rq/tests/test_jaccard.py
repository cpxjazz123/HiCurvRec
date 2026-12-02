"""Issue #351 mechanism tests: cosine mapping, Huber zero point, pair invariants, zero coefficient, gradient cap."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / "tools/research/stage2/contract.py").is_file())
REPO = ROOT
sys.path.insert(0, str(TREE))
import jaccard as jc  # noqa: E402


def test_cosine_mapping_endpoints_and_orthogonal():
    a = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    b = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    s = jc.cosine_similarity(a, b)
    assert abs(float(s[0]) - 1.0) < 1e-6
    assert abs(float(s[1]) - 0.5) < 1e-6


def test_huber_is_zero_at_exact_match_and_symmetric():
    x = torch.tensor([0.0, 0.3, 1.0])
    assert float(jc.jaccard_huber(x, x)) == 0.0
    assert abs(float(jc.jaccard_huber(torch.tensor([0.0]), torch.tensor([1.0])) -
                     jc.jaccard_huber(torch.tensor([1.0]), torch.tensor([0.0])))) < 1e-6


def test_pair_table_invariants():
    data = np.load(REPO / "results/research/issue351/pairs_351.npz")
    pair, j = data["pair"], data["jaccard"]
    assert pair.shape[1] == 2 and len(pair) == len(j)
    assert (pair[:, 0] != pair[:, 1]).all()
    assert (pair >= 0).all() and (pair < 9922).all()
    assert (j >= 0).all() and (j <= 1).all()
    assert (j == 0).any() and (j > 0).any()


def test_zero_coefficient_is_a_no_op():
    emb = torch.zeros(9922, 768)
    aux = jc.JaccardAux(REPO, "TIGER_2018_jaccard_rq", emb, torch.device("cpu"), 1, 0, coeff=0.0)
    enc = torch.nn.Linear(768, 32)
    stats = aux.step(type("M", (), {"encoder": enc})())
    assert stats["shifted"] == 0 and stats["aux_loss"] == 0.0
    assert all(p.grad is None for p in enc.parameters())


def test_gradient_cap_at_most_ten_percent():
    emb = torch.from_numpy(np.load(REPO / "stage1_GeneEmbedding/output_2018/sentence_t5.npy").astype(np.float32))
    enc = torch.nn.Sequential(torch.nn.Linear(768, 128), torch.nn.ReLU(), torch.nn.Linear(128, 32))
    model = type("M", (), {"encoder": enc})()
    aux = jc.JaccardAux(REPO, "TIGER_2018_jaccard_rq", emb, torch.device("cpu"), 1, 0, coeff=1.0)
    idx = np.arange(aux.batch_per_rank)
    pair = torch.from_numpy(aux.pair[idx])
    out = enc(emb[pair.reshape(-1)]).view(len(idx), 2, -1)
    loss = jc.cosine_similarity(out[:, 0], out[:, 1]).pow(2).mean()
    loss.backward()
    native = torch.sqrt(sum(p.grad.pow(2).sum() for p in enc.parameters()))
    before = [p.grad.detach().clone() for p in enc.parameters()]
    stats = aux.step(model)
    shift = torch.sqrt(sum((p.grad - g).pow(2).sum() for p, g in zip(enc.parameters(), before)))
    assert stats["shifted"] == 1
    assert float(shift) <= 0.1 * float(native) * (1.0 + 1e-4) + 1e-12
