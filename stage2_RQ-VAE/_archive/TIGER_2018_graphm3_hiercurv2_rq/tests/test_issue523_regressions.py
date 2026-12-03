"""Issue #523 regressions: readout curvature activation and external grad sync."""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn as nn

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import ricci as RC  # noqa: E402
import train_rqvae as T  # noqa: E402
from model.model import RQVAE  # noqa: E402


def _config(dim=32):
    return SimpleNamespace(
        hidden_sizes=(8,), codebook_dim=dim, codebook_num=3,
        codebook_size=(8, 8, 8), dropout=0.0, beta=0.25, vq_type="vq",
        ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50,
    )


def test_hier_graph_loss_requires_cold_curvature():
    head = RC.HierGyroLinear(8, 4)
    with pytest.raises(TypeError):
        RC.hier_graph_loss(head, torch.randn(2, 8), torch.randn(2, 8),
                           torch.zeros(2, 4), torch.ones(2, dtype=torch.bool),
                           torch.zeros(2, 4), torch.zeros(4), weight=0.02)


def test_readout_curvature_drives_the_whole_field_from_the_aux_loss_alone():
    torch.manual_seed(101)
    head = RC.HierGyroLinear(32, 32)
    field = RC.HierCurvField()
    field.alpha0.data.normal_(0, 0.2)
    field.w_kappa.data.normal_(0, 0.05)
    field.alpha3.data.normal_(0, 0.2)
    z12 = torch.randn(6, 32)
    q3 = torch.randn(6, 32)
    quantized = z12 + q3
    c12 = field.prefix_curvatures(quantized)
    c3 = field.level3_curvatures()
    target = torch.zeros(6, 32)
    aux = RC.hier_graph_loss(head, z12, q3, target, torch.ones(6, dtype=torch.bool),
                             c12, c3, cold_curvature=False, weight=0.02)
    aux.backward()
    for name in ("alpha0", "w_kappa", "alpha3"):
        grad = getattr(field, name).grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0, name
    # The mutation (cold_curvature=True) must kill every field gradient.
    head.zero_grad(set_to_none=True)
    field.zero_grad(set_to_none=True)
    frozen = RC.hier_graph_loss(head, z12, q3, target, torch.ones(6, dtype=torch.bool),
                                c12, c3, cold_curvature=True, weight=0.02)
    frozen.backward()
    for name in ("alpha0", "w_kappa", "alpha3"):
        assert getattr(field, name).grad is None, name


def test_sync_helper_covers_every_head_and_field_tensor_and_the_clip():
    model = RQVAE(_config(), in_dim=32)
    head = RC.HierGyroLinear(32, 8)
    field = RC.HierCurvField()
    selections = []
    seen_sync = []
    with mock.patch.object(T.dist, "all_reduce",
                           side_effect=lambda grad, op: seen_sync.append(id(grad))), \
            mock.patch.object(T.torch.nn.utils, "clip_grad_norm_",
                              side_effect=lambda params, norm: selections.append(
                                  {id(p) for p in params})):
        for p in list(head.parameters()) + list(field.parameters()):
            p.grad = torch.ones_like(p)
        external = T.sync_and_clip_external_grads(model, head, field, 4, 1.0)
    expected = {id(g) for p in list(head.parameters()) + list(field.parameters())
                for g in [p.grad]}
    assert set(seen_sync) == expected
    assert len(external) == len(list(head.parameters()) + list(field.parameters()))
    assert selections and selections[0] >= ({id(p) for p in model.parameters()}
                                             | {id(p) for p in list(head.parameters())
                                                + list(field.parameters())})


def test_trainer_passes_cold_curvature_false_at_every_call_site():
    source = (TREE / "train_rqvae.py").read_text()
    calls = [chunk for chunk in source.split("RC.hier_graph_loss(")[1:]]
    assert len(calls) == 3
    for chunk in calls:
        body = chunk.split(")", 1)[0]
        assert "cold_curvature=False" in body


def test_mutation_removing_field_from_the_sync_list_is_detected():
    field = RC.HierCurvField()
    head = RC.HierGyroLinear(32, 8)
    synced = []
    with mock.patch.object(T.dist, "all_reduce",
                           side_effect=lambda grad, op: synced.append(id(grad))):
        for p in head.parameters():
            p.grad = torch.ones_like(p)
        for p in field.parameters():
            p.grad = torch.ones_like(p)
        external = T.sync_and_clip_external_grads(object(), head, field, 2, 0.0)
    field_ids = {id(p.grad) for p in field.parameters()}
    assert field_ids and field_ids <= set(synced)
    assert len(external) == len(list(head.parameters())) + len(list(field.parameters()))
