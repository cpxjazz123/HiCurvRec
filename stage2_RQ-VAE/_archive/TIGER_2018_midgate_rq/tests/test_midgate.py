"""Issue #349 mechanism tests: CN gate boundary, anchor mapping, zero coefficient, gradient cap."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / "tools/research/stage2/contract.py").is_file())
REPO = ROOT
sys.path.insert(0, str(TREE))
sys.path.insert(0, str(REPO / "results/research/issue349"))
import build_midgate_349 as build  # noqa: E402
import midgate as mg  # noqa: E402


def _und_with_common(k: int):
    """m and b share exactly k common neighbours; every common neighbour links only to m,b."""
    n = 2 + k
    rows, cols = [], []
    def add(u, v):
        rows.extend([u, v]); cols.extend([v, u])
    add(0, 1)
    for c in range(2, n):
        add(0, c); add(1, c)
    return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))


def test_cn_boundary_excludes_100_includes_101():
    und100 = _und_with_common(100)
    und101 = _und_with_common(101)
    assert (0, 1) not in set(build.qualifying_anchors(und100))
    assert (0, 1) in set(build.qualifying_anchors(und101))
    assert (1, 0) in set(build.qualifying_anchors(und101))


def test_anchor_mapping_and_gate_on_the_built_table():
    data = np.load(REPO / "results/research/issue349/midgate_349.npz")
    quad = data["quad"]
    assert quad.shape[1] == 4
    assert (data["cn"] > int(data["cn_limit"])).all()
    assert data["anchor"][0] == "M->B"
    # the anchor is the M->B edge of the quadruple: B is the third column
    assert (data["cn"] >= 101).all()


def test_gate_violation_is_rejected():
    data = np.load(REPO / "results/research/issue349/midgate_349.npz")
    q = data["quad"][:4]
    target = np.load(REPO / "results/research/issue349/target_TIGER_2018_midgate_rq.npy")[:4]
    tmp = REPO / "results/research/issue349/_test_tmp"
    (tmp / "results/research/issue349").mkdir(parents=True, exist_ok=True)
    np.savez(tmp / "results/research/issue349/midgate_349.npz",
             quad=q, cn=np.array([101, 100, 101, 101]), cn_limit=np.int64(100),
             mu_sd=data["mu_sd"])
    np.save(tmp / "results/research/issue349/target_TIGER_2018_midgate_rq.npy", target)
    try:
        mg.MidpointAux(tmp, "TIGER_2018_midgate_rq", torch.zeros(9922, 768),
                       torch.device("cpu"), 1, 0)
        raise AssertionError("a CN of 100 must be rejected")
    except ValueError:
        pass
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


def test_zero_coefficient_returns_zero_and_touches_nothing():
    emb = torch.zeros(9922, 768)
    aux = mg.MidpointAux(REPO, "TIGER_2018_midgate_rq", emb, torch.device("cpu"), 1, 0, coeff=0.0)
    model = torch.nn.Module()
    model.encoder = torch.nn.Linear(768, 32)
    before = [p.grad for p in model.encoder.parameters()]
    stats = aux.step(model)
    assert stats["aux_loss"] == 0.0 and stats["scale"] == 0.0 and stats["shifted"] == 0
    assert all(p.grad is None for p in model.encoder.parameters()) and before == [None, None]


def test_gradient_cap_is_at_most_ten_percent():
    emb = torch.from_numpy(np.load(REPO / "stage1_GeneEmbedding/output_2018/sentence_t5.npy").astype(np.float32))
    model = torch.nn.Module()
    model.encoder = torch.nn.Sequential(torch.nn.Linear(768, 128), torch.nn.ReLU(), torch.nn.Linear(128, 32))
    aux = mg.MidpointAux(REPO, "TIGER_2018_midgate_rq", emb, torch.device("cpu"), 1, 0, coeff=1.0)
    idx = np.arange(aux.batch_per_rank)
    quad = torch.from_numpy(aux.quad[idx]).reshape(-1)
    out = model.encoder(emb[quad]).view(len(idx), 4, -1)
    loss = mg.midpoint_deviation(out).sum() * 1e-3
    loss.backward()
    native = torch.sqrt(sum(p.grad.pow(2).sum() for p in model.encoder.parameters()))
    before = [p.grad.detach().clone() for p in model.encoder.parameters()]
    stats = aux.step(model)
    shift = torch.sqrt(sum((p.grad - g).pow(2).sum()
                           for p, g in zip(model.encoder.parameters(), before)))
    assert stats["shifted"] == 1
    assert float(shift) <= 0.1 * float(native) * (1.0 + 1e-4) + 1e-12
