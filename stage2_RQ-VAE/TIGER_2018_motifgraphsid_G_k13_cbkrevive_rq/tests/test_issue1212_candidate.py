"""Issue #1212 candidate tests: original structural target + #1210 revival."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
ROOT = next(parent for parent in TREE.parents if (parent / "stage2_RQ-VAE").is_dir())
if str(TREE) not in sys.path:
    sys.path.insert(0, str(TREE))

import motifgraphsid as M  # noqa: E402
import train_rqvae as T  # noqa: E402
from distances import build_distance  # noqa: E402
from losses import build_loss  # noqa: E402
from model import RQVAE  # noqa: E402


EXPECTED = {
    "full": (
        "TIGER_2018_motifgraphsid_G_full_cbkrevive_rq",
        "c98d01233dfe12ba389bd501ae6f0d55242662b4c6b2fb137c46e8ccedf76013",
        "7b3005c8055b1eda606dccc994992423aee1bacd89b02b98024d9401a1b91187",
        9885 / 9922,
    ),
    "p4": (
        "TIGER_2018_motifgraphsid_G_p4_cbkrevive_rq",
        "a9bbdf6b79415b2c56c487f39d77d1655d9ccdfd4d3928871fa500e3f9d26ceb",
        "810d3d10e709c861826f9b5b8c2251fbbe656b0e6fb2a5dce34cf66d8892eec7",
        9885 / 9922,
    ),
    "k13": (
        "TIGER_2018_motifgraphsid_G_k13_cbkrevive_rq",
        "4e262db125472e8a0360796cef2ed55328bd4fd665ac797c22c92a420ed4d579",
        "fef213a10e8af31d1a32e14ac5ec0780fc87ee8ddefedbedf5ad46983c99c135",
        9883 / 9922,
    ),
    "c4": (
        "TIGER_2018_motifgraphsid_G_c4_cbkrevive_rq",
        "15aeac4eb5bd9a5bd32ede346b5cc9359f608174b14868a87f580b1741fde4ad",
        "b338a917582b9412d3570e3a1a634e151628476f057ab523731aa48908969a3d",
        9416 / 9922,
    ),
}


def _group() -> str:
    for key in EXPECTED:
        if f"_G_{key}_cbkrevive_rq" in TREE.name:
            return key
    raise AssertionError(TREE.name)


def _small_cfg():
    return SimpleNamespace(
        hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
        codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq",
        ema_decay=0.99, fix_code_embs=False, sk_epsilon=-1.0, sk_iters=-1,
    )


def _revival_cfg():
    return SimpleNamespace(
        hidden_sizes=[8], codebook_num=2, codebook_size=(8, 8),
        codebook_dim=4, dropout=0.0, beta=0.25, vq_type="vq",
        ema_decay=0.99, fix_code_embs=False, sk_epsilon=-1.0, sk_iters=0,
    )


def test_contract_constants_and_frozen_config():
    arm, _, _, _ = EXPECTED[_group()]
    assert T.ARM_NAME == arm
    assert T.EPOCHS == 1000
    assert T.BATCH_SIZE_PER_RANK == 4096
    assert T.CODEBOOK_NUM == 3
    assert tuple(T.CODEBOOK_SIZE) == (256, 256, 256)
    assert T.CODEBOOK_DIM == 32
    assert T.SEED == 42
    assert T.CODEBOOK_REVIVAL_INTERVAL == 10
    assert T.STRUCTURE_ENABLED is True
    assert T.STRUCTURE_WEIGHT == 0.05
    assert T.STRUCTURE_HUBER_DELTA == 1.0
    assert T.STRUCTURE_COORD_DIM == 32
    assert T.STRUCTURE_SEED == 42
    assert T.CONFIG.sha256 == hashlib.sha256(
        (TREE / "config" / "train_config.json").read_bytes()
    ).hexdigest()


def test_frozen_structural_target_is_hash_bound_and_matches_variant():
    group = _group()
    arm, expected_sha, expected_digest, expected_coverage = EXPECTED[group]
    assert T.ARM_NAME == arm
    assert T.MOTIF_TARGET.is_file()
    assert hashlib.sha256(T.MOTIF_TARGET.read_bytes()).hexdigest() == expected_sha
    assert M.TARGET_SHA256 == expected_sha
    assert M.TARGET_DIGEST == expected_digest
    target = T.MotifTarget(T.MOTIF_TARGET)
    assert target.digest == expected_digest
    assert target.seed == 42 and target.coord_dim == 32
    assert target.item_ids.shape == (9922,)
    assert np.allclose(target.coverage, expected_coverage, atol=1e-12, rtol=0.0)
    assert np.allclose(
        np.linalg.norm(target.coords[target.valid], axis=1), 1.0, atol=1e-5, rtol=0.0
    )
    assert np.all(target.coords[~target.valid] == 0.0)


def test_hard_quantized_forward_and_structural_distillation_gradients():
    torch.manual_seed(0)
    cfg = _small_cfg()
    model = RQVAE(cfg, in_dim=8, distance=build_distance())
    x = torch.randn(6, 8)
    reconstructed, quant_parts, _, tokens, quantized = model(x, return_quantized=True)
    expected = sum(model.rq.vq_layers[level].embed_code(tokens[:, level])
                   for level in range(3))
    assert torch.allclose(quantized, expected, atol=1e-5, rtol=0.0)
    target = T.MotifTarget(T.MOTIF_TARGET)
    coords, valid = target.tensors(torch.device("cpu"))
    ids = torch.arange(6)
    rq_loss, _ = build_loss(cfg)(reconstructed, x, quant_parts)
    head = M.build_readout(8, 32)
    aux = M.structure_distillation_loss(
        head, quantized, coords[ids], valid[ids], weight=0.05, delta=1.0
    )
    total = rq_loss + aux
    assert torch.isfinite(total)
    total.backward()
    head_grads = [p.grad for p in head.parameters() if p.grad is not None]
    assert head_grads and all(torch.isfinite(g).all() for g in head_grads)
    assert any(float(g.abs().sum()) > 0 for g in head_grads)
    encoder_grads = [p.grad for p in model.encoder.parameters() if p.grad is not None]
    assert encoder_grads and any(float(g.abs().sum()) > 0 for g in encoder_grads)
    assert all(torch.isfinite(g).all() for g in encoder_grads)


def test_codebook_revival_is_preserved_and_combines_with_structural_loss():
    torch.manual_seed(123)
    x = torch.randn(64, 6)
    model = RQVAE(_revival_cfg(), in_dim=6, distance=build_distance())
    with torch.no_grad():
        for layer in model.rq.vq_layers:
            layer.embed.weight.zero_()
    before = [layer.embed.weight.detach().clone() for layer in model.rq.vq_layers]
    report = model.revive_dead_codes(x)
    assert len(report) == 2
    for level, stats in enumerate(report):
        assert stats["before_used"] == 1
        assert stats["dead_before"] == 7
        assert stats["revived"] == 7
        assert stats["after_used"] == 8
        assert stats["after_dead"] == 0
        assert torch.equal(model.rq.vq_layers[level].embed.weight[0], before[level][0])
        assert torch.isfinite(model.rq.vq_layers[level].embed.weight).all()
    after = [layer.embed.weight.detach().clone() for layer in model.rq.vq_layers]
    second = model.revive_dead_codes(x)
    assert all(stats["dead_before"] == 0 and stats["revived"] == 0 for stats in second)
    for layer, snapshot in zip(model.rq.vq_layers, after):
        assert torch.equal(layer.embed.weight, snapshot)

    reconstructed, quant_parts, _, _, quantized = model(x[:32], return_quantized=True)
    target = T.MotifTarget(T.MOTIF_TARGET)
    coords, valid = target.tensors(torch.device("cpu"))
    head = M.build_readout(4, 32)
    aux = M.structure_distillation_loss(
        head, quantized, coords[:32], valid[:32], weight=0.05, delta=1.0
    )
    rq_loss, _ = build_loss(_revival_cfg())(reconstructed, x[:32], quant_parts)
    total = rq_loss + aux
    assert torch.isfinite(total)
    total.backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0
               for p in head.parameters())
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0
               for p in model.encoder.parameters())


def test_trainer_wiring_uses_revival_and_original_structural_loss():
    source = (TREE / "train_rqvae.py").read_text(encoding="utf-8")
    assert "CODEBOOK_REVIVAL_INTERVAL = 10" in source
    assert "STRUCTURE_WEIGHT      = 0.05" in source
    assert "MotifTarget(MOTIF_TARGET)" in source
    assert "structure_distillation_loss(" in source
    assert "revive_dead_codes(" in source
    assert "return_quantized=True" in source
    assert "dist.broadcast(layer.embed.weight.data, src=0)" in source
    assert "dist.all_reduce(parameter.grad" in source
    assert "list(model.parameters()) + list(head.parameters())" in source
    assert T.CONFIG.sha256 == "00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64"
