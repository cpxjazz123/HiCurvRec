"""Issue #1126: nested curvature targets and hierarchical prefix loss."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.sparse.csgraph import connected_components

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
BASE = ROOT / "stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq"
TARGET = ROOT / "results/research/issue1128/target/motif_recip_coarseL1.npz"
IDENTITY = ROOT / "results/research/issue1128/TARGET_IDENTITY.json"
PHASE1 = ROOT / "results/research/issue956/graphrecip_k64_base_coords.npz"
sys.path.insert(0, str(TREE))

import nestedgate as NG  # noqa: E402
import graphrecip as GR  # noqa: E402
from model import RQVAE  # noqa: E402


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _setup():
    graph = GR.load_forward(ROOT / "assets/behavior_graph_2018/forward.npz")
    cal = NG.edge_curvatures(graph)
    degree = np.asarray(cal["degree"], dtype=np.int64)
    valid = degree > 0
    av = cal["adjacency"][valid][:, valid]
    ncomp, labels = connected_components(av, directed=False)
    l, _, _ = NG.symmetric_normalized_laplacian(av)
    with np.load(PHASE1, allow_pickle=False) as phase:
        z = np.asarray(phase["coords"], dtype=np.float64)[valid]
        assert np.array_equal(np.asarray(phase["valid"], dtype=bool), valid)
    full_labels = np.full(cal["adjacency"].shape[0], -1, dtype=np.int64)
    full_labels[np.flatnonzero(valid)] = labels
    return cal, valid, av, ncomp, labels, l, z, full_labels


def test_coarse_l1_targets_p0_and_composition():
    cal, valid, av, ncomp, labels, l, z, full_labels = _setup()
    betas = NG.component_betas(cal, labels, full_labels, ncomp)
    t = float(np.exp(-cal["mean_abs_edge_curvature"]))
    z1, z2, z3, info = NG.nested_targets(labels, z, av, l, t, betas)
    assert z1.shape == z2.shape == z3.shape == (z.shape[0], 32)
    assert np.all(np.isfinite(z1)) and np.all(np.isfinite(z2))
    assert info["p0_error_z1"] < 1e-10 and info["p0_error_z2"] < 1e-10
    assert np.array_equal(z2, z)
    assert np.array_equal(z3, z)
    # v53 only coarsens L1; L2/L3 are exactly Phase1 Z.
    assert np.allclose(z1, NG.compose_target(labels, NG.compose_target(labels, z, av, l, t, betas)[0], av, l, t, betas)[0], atol=1e-12)
    assert info["dirichlet_z1"] < info["dirichlet_z2"]
    assert info["dirichlet_z2"] == info["dirichlet_z3"]
    assert info["g2_beta1_max_abs_diff"] < 1e-10
    assert info["g2_exp2_max_abs_diff"] > 1e-3


def test_beta_zero_is_phase1_bitwise():
    cal, _, av, ncomp, labels, l, z, _ = _setup()
    t = float(np.exp(-cal["mean_abs_edge_curvature"]))
    z1, z2, z3, _ = NG.nested_targets(labels, z, av, l, t, np.zeros(ncomp))
    assert np.array_equal(z1, z) and np.array_equal(z2, z) and np.array_equal(z3, z)


def test_zero_gate_is_phase1_for_all_three_targets():
    graph = GR.load_forward(ROOT / "assets/behavior_graph_2018/forward.npz")
    ids = np.asarray(np.load(ROOT / "assets/behavior_graph_2018/item_ids.npy", allow_pickle=False), dtype=np.int64)
    arrays, identity = NG.build_target(graph, ids, zero_gate=True)
    assert identity["gate"] == "zero_curvature_phase1"
    with np.load(PHASE1, allow_pickle=False) as phase:
        for level in (1, 2, 3):
            assert np.array_equal(np.asarray(arrays[f"raw{level}"]), np.asarray(phase["raw"]))
            assert np.array_equal(np.asarray(arrays[f"coords{level}"]), np.asarray(phase["coords"]))
            assert np.array_equal(np.asarray(arrays[f"mu{level}"]), np.asarray(phase["mu"]))
            assert np.array_equal(np.asarray(arrays[f"sd{level}"]), np.asarray(phase["sd"]))


def test_target_rank_shapes_and_masks():
    target = NG.NestedGraphTarget(TARGET)
    assert target.raw1.shape == target.raw2.shape == target.raw3.shape == (9922, 32)
    assert int(target.valid.sum()) == 2052
    assert target.rank == 32
    assert target.beta_rows == 1563
    assert target.beta_mask.sum() < target.valid.sum()
    for arr in (target.coords1, target.coords2, target.coords3):
        assert np.all(np.isfinite(arr))
    assert np.linalg.matrix_rank(target.coords3[target.valid]) == 32
    identity = json.loads(IDENTITY.read_text())
    assert identity["target_sha256"] == _sha(TARGET)
    assert identity["zero_mode_projection_error_z1"] < 1e-10
    assert identity["zero_mode_projection_error_z2"] == 0.0
    assert identity["g2_beta1_max_abs_diff"] < 1e-10
    assert identity["dirichlet_z1"] < identity["dirichlet_z2"]
    assert identity["dirichlet_z2"] == identity["dirichlet_z3"]


def test_prefix_quantized_sums_to_model_quantized():
    import train_rqvae as trainer
    torch.manual_seed(0)
    model = RQVAE(trainer._tokenizer_config(), in_dim=32).eval()
    x = torch.randn(8, 32)
    with torch.no_grad():
        _, _, _, tokens, quantized = model(x, return_quantized=True)
        q1, q2 = NG.prefix_quantized(model, tokens)
        q3 = q2 + model.rq.vq_layers[2].embed_code(tokens[:, 2])
    assert tokens.shape == (8, 3)
    assert q1.shape == q2.shape == q3.shape == (8, 32)
    assert torch.allclose(q1 + model.rq.vq_layers[1].embed_code(tokens[:, 1]) + model.rq.vq_layers[2].embed_code(tokens[:, 2]), quantized, atol=1e-5)


def test_nested_loss_masks_equal_weights_and_shared_head():
    class FakeTarget:
        def __init__(self):
            self.z = {"z1": torch.ones(4, 32), "z2": torch.ones(4, 32), "z3": torch.ones(4, 32)}
            self.valid = torch.tensor([True, True, False, False])
            self.beta_mask = torch.tensor([True, True, False, False])
        def tensors(self, device):
            return {**{k: v.to(device) for k, v in self.z.items()},
                    "valid": self.valid.to(device), "beta_mask": self.beta_mask.to(device),
                    "ids": torch.arange(4, device=device)}

    head = torch.nn.Linear(32, 32, bias=False)
    with torch.no_grad():
        head.weight.zero_()
    q = torch.ones(4, 32)
    fake = FakeTarget()
    total, terms = NG.nested_graph_loss(head, q, q, q, fake, torch.arange(4), weight=1.0, delta=0.1)
    assert all(abs(float(x) - 0.95) < 1e-6 for x in terms)
    assert abs(float(total) - 0.95) < 1e-6
    # Invalid rows in Q3 cannot leak into the L3 term; beta=0 rows cannot
    # leak into L1/L2 (all beta rows are the only test target rows).
    q3_bad = torch.ones(4, 32); q3_bad[2:] = 10.0
    total_bad, terms_bad = NG.nested_graph_loss(head, q, q, q3_bad, fake, torch.arange(4), weight=1.0)
    assert abs(float(terms_bad[2]) - 0.95) < 1e-6
    assert abs(float(total_bad) - 0.95) < 1e-6
    assert head.weight.shape == (32, 32)


def test_trainer_uses_nested_target_and_no_training_path():
    import train_rqvae as trainer
    text = (TREE / "train_rqvae.py").read_text()
    assert "NestedGraphTarget" in text and "nested_graph_loss" in text
    assert "graph_coordinate_loss" not in text
    assert Path(trainer.MOTIF_TARGET) == TARGET
    assert Path(trainer.MOTIF_IDENTITY) == IDENTITY
    for name in ("model.py", "utils.py", "__init__.py", "layers.py"):
        assert _sha(TREE / "model" / name) == _sha(BASE / "model" / name), name
    assert tuple(trainer.CODEBOOK_SIZE) == (256, 256, 256)
    assert not (TREE / "target_identity.json").exists()
    assert "stage2_start" not in text
