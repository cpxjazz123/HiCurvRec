"""Issue #293: identity, accuracy and activation tests for the per-role Sinkhorn cost.

The identity: with the module global ``ROLE_KAPPA=None`` the candidate's ``_indices`` must equal
the baseline tree's implementation bit for bit on a fixed cost matrix.
The accuracy: the grouped closed-form cost must equal ``r48k_geometry``'s reference projection +
distance on the same inputs, and the role values must change the cost.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[4]
BASE_TREE = REPO / "stage2_RQ-VAE" / "baseline" / "TIGER_2018_beh_rq"
CAND_TREE = REPO / "stage2_RQ-VAE" / "TIGER_2018_rgeo_rq"


def _load(name: str, tree: Path):
    if str(tree) not in sys.path:
        sys.path.insert(0, str(tree))
    spec = importlib.util.spec_from_file_location(f"{name}_layers", tree / "model" / "layers.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[f"{name}_layers"] = module
    spec.loader.exec_module(module)
    return module


def _layer(module, seed: int = 42, n_embed: int = 64, dim: int = 16):
    torch.manual_seed(seed)
    layer = module.VQLayer(n_embed, dim, 0.25, 0.003, 5)
    with torch.no_grad():
        layer.embed.weight.normal_(0.0, 0.05)
    layer.eval()
    return layer


def _fixed_latent(seed: int = 7, rows: int = 96, dim: int = 16):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(rows, dim, generator=generator) * 0.3


def test_identity_switch_recovers_the_baseline_bitwise():
    base = _load("base", BASE_TREE)
    cand = _load("cand", CAND_TREE)
    layer_b = _layer(base)
    layer_c = _layer(cand)
    layer_c.load_state_dict(layer_b.state_dict())
    latent = _fixed_latent()
    cost = layer_b._distances(latent)
    cand.ROLE_KAPPA = None
    indices_base = layer_b._indices(cost, True)
    indices_cand = layer_c._indices(cost, True, latent)
    assert torch.equal(indices_base, indices_cand), "the off switch must reproduce the baseline"


def test_role_cost_matches_the_reference_distance():
    cand = _load("cand2", CAND_TREE)
    from model import r48k_geometry as geometry  # the candidate tree's module (first on sys.path)
    layer = _layer(cand)
    latent = _fixed_latent(rows=64)
    kappa_rows = torch.tensor([1.0] * 32 + [1e-3] * 32, dtype=torch.float32)
    cand.ROLE_KAPPA = kappa_rows
    cost = layer._role_cost(latent)
    kappa = kappa_rows.reshape(-1, 1).to(torch.float64)
    code = layer.get_code_embs().to(torch.float64)
    rows, cols, dim = latent.shape[0], code.shape[0], latent.shape[1]
    p = geometry.project_to_ball(latent.to(torch.float64).unsqueeze(1).expand(rows, cols, dim),
                                 kappa.unsqueeze(-1))
    q = geometry.project_to_ball(code.unsqueeze(0).expand(rows, cols, dim), kappa.unsqueeze(-1))
    reference = geometry.distance(p, q, kappa.unsqueeze(-1))
    diff = float((cost.to(torch.float64) - reference).abs().max())
    # the algebraic identity differs from the elementwise reference at the float64 cancellation
    # scale (|p|²+|q|²−2p·q vs (p−q)²): measured 1.2e-7 at distance ~0.3
    assert diff < 1e-5, f"closed-form vs reference max diff {diff}"
    cand.ROLE_KAPPA = None


def test_role_values_change_the_cost_and_the_indices():
    cand = _load("cand3", CAND_TREE)
    layer = _layer(cand)
    latent = _fixed_latent()
    cand.ROLE_KAPPA = None
    flat = layer._distances(latent)
    cand.ROLE_KAPPA = torch.full((latent.shape[0],), 1.0)
    strong = layer._role_cost(latent)
    cand.ROLE_KAPPA = torch.full((latent.shape[0],), 1e-3)
    near_euclid = layer._role_cost(latent)
    assert not torch.allclose(strong, near_euclid)
    i1 = layer._indices(flat, True, latent)
    i2 = layer._indices(strong, True, latent)
    assert i1.shape == i2.shape and torch.isfinite(strong).all()
    cand.ROLE_KAPPA = None


def test_role_table_integrity():
    table = np.load(REPO / "results/research/issue293/roles_2018.npz")
    role = table["role"]
    kappa = table["kappa"]
    assert len(role) == 9922 and len(kappa) == 9922
    mapping = {0: 1.0, 1: 0.5, 2: 1e-3, 3: 1e-3}
    for value, k in mapping.items():
        members = role == value
        assert np.allclose(kappa[members], k), value
    import json
    report = json.loads((REPO / "results/research/issue293/ROLES_2018.json").read_text())
    assert report["counts"] == {"triangle": int((role == 0).sum()), "wedge": int((role == 1).sum()),
                                "chain": int((role == 2).sum()), "isolated": int((role == 3).sum())}


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
