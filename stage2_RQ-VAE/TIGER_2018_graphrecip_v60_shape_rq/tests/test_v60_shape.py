import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import sparse
from scipy.sparse.csgraph import connected_components

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
sys.path.insert(0, str(TREE))

import shape_mode as SM
import v60_wiring as W
import train_rqvae as T

pytestmark = pytest.mark.skipif(
    not (ROOT / 'assets' / 'behavior_graph_2018' / 'forward.npz').exists(),
    reason='host-local frozen graph asset is unavailable',
)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_model_files_are_four_of_four_identical_to_baseline():
    base = ROOT / 'stage2_RQ-VAE' / 'euclidean_5motif' / 'TIGER_2018_graphrecip_k64_base_rq' / 'model'
    files = sorted(p.name for p in (TREE / 'model').glob('*.py'))
    assert files == ['__init__.py', 'layers.py', 'model.py', 'utils.py']
    for name in files:
        assert _sha(TREE / 'model' / name) == _sha(base / name), name


def test_constant_curvature_has_zero_shape_mode():
    a = sparse.csr_matrix(np.array([
        [0, 1, 0, 1],
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [1, 0, 1, 0],
    ], dtype=np.float64))
    rows, cols = np.triu_indices(4, k=1)
    keep = np.asarray(a[rows, cols]).ravel() != 0
    rows, cols = rows[keep], cols[keep]
    cal = {
        'adjacency': a,
        'edges': np.stack([rows, cols], axis=1).astype(np.int64),
        'degree': np.asarray(a.sum(axis=1)).ravel(),
        'orth': np.zeros(len(rows), dtype=np.float64),
        'weights': np.ones(len(rows), dtype=np.float64),
        'scale': 1.0,
        'n_edges': len(rows),
    }
    out = SM.shape_target(Path('/dev/null'), calibration=cal)
    residual = np.ones((4, 32))
    delta = SM.delta_target(residual, out).numpy()
    assert np.all(delta == 0.0)
    assert np.all(out['betas'] == 0.0)
    assert out['components'] == 1


def test_real_shape_mode_has_zero_component_mean():
    graph = ROOT / 'assets' / 'behavior_graph_2018' / 'forward.npz'
    out = SM.shape_target(graph)
    assert out['valid'].sum() == 2052
    assert out['edge_count'] == 3578
    assert out['laplacian_row_sum_max'] < 1e-12
    rng = np.random.default_rng(7)
    residual = rng.normal(size=(out['valid'].size, 32))
    delta = SM.delta_target(residual, out).numpy()
    for c in range(out['components']):
        idx = np.flatnonzero(out['component_labels'] == c)
        if idx.size:
            assert np.max(np.abs(delta[idx].mean(axis=0))) < 1e-12


def test_l1_is_frozen_and_gradient_isolated():
    torch.manual_seed(42)
    cfg = T._tokenizer_config()
    device = torch.device('cpu')
    phase1 = W.load_phase1(cfg, 768, device)
    trainable = W.load_trainable(cfg, 768, device)
    head = W.build_head(32).to(device)
    x = torch.randn(8, 768)
    before = W.frozen_l1(phase1, x)[1].clone()
    out = W.forward_v60(trainable, phase1, x)
    target = torch.randn(8, 32)
    valid = torch.ones(8, dtype=torch.bool)
    loss = torch.nn.functional.mse_loss(out['reconstructed'], x) + out['quant_loss']
    loss = loss + SM.shape_loss(head, out['residual'], target, valid, weight=0.02)
    loss.backward()
    optimizer = torch.optim.AdamW(list(trainable.parameters()) + list(head.parameters()), lr=1e-3)
    l1_before = trainable.rq.vq_layers[0].embed.weight.detach().clone()
    optimizer.step()
    assert torch.equal(l1_before, trainable.rq.vq_layers[0].embed.weight.detach())
    assert all(p.grad is None for p in phase1.parameters())
    assert trainable.rq.vq_layers[0].embed.weight.grad is None
    assert trainable.rq.vq_layers[1].embed.weight.grad is not None
    assert trainable.rq.vq_layers[2].embed.weight.grad is not None
    assert trainable.encoder.mlp[1].weight.grad is not None
    after = W.frozen_l1(phase1, x)[1]
    assert torch.equal(before, after)


def test_offline_precheck_records_readout_gate_and_l1_alignment():
    import json
    p = TREE / 'offline_precheck.json'
    payload = json.loads(p.read_text())
    assert payload['beta_zero_fraction'] < 0.95
    assert payload['delta_norm_max'] >= 1e-6
    assert payload['degree_gate_pass'] is True
    assert payload['l1_equal_to_phase1_sid'] is True
    assert payload['l1_mismatches'] == 0
    assert payload['non_absorbable_ratio_ge_0.10'] is True
    assert payload['inert'] is False
    assert payload['status'] == 'PASS'
    assert payload['readout_first_minibatch_non_absorbable_ratio'] >= 0.10
    assert payload['readout_1024_non_absorbable_ratio'] >= 0.10
    assert payload['zero_mode_max_abs'] <= 1e-12


def test_dense_reference_agrees_with_production_shape_mode():
    import shape_reference
    graph_path = ROOT / 'assets' / 'behavior_graph_2018' / 'forward.npz'
    cal = SM.edge_curvatures(graph_path)
    info = SM.shape_target(graph_path, calibration=cal)
    rng = np.random.default_rng(42)
    residual = rng.normal(size=(cal['adjacency'].shape[0], 32)).astype(np.float64)
    prod = SM.delta_target(residual, info).numpy()
    ref = shape_reference.shape_reference(cal, residual)
    assert np.max(np.abs(prod - ref)) < 1e-10


def test_delta_has_zero_component_mean_and_scales_with_beta():
    graph_path = ROOT / 'assets' / 'behavior_graph_2018' / 'forward.npz'
    cal = SM.edge_curvatures(graph_path)
    info = SM.shape_target(graph_path, calibration=cal)
    rng = np.random.default_rng(1)
    residual = rng.normal(size=(cal['adjacency'].shape[0], 32)).astype(np.float64)
    delta = SM.delta_target(residual, info).numpy()
    for c in range(info['components']):
        idx = np.flatnonzero(info['component_labels'] == c)
        if idx.size:
            assert np.max(np.abs(delta[idx].mean(axis=0))) < 1e-12
    assert np.all(delta[~info['valid']] == 0.0)
    assert np.max(np.linalg.norm(delta, axis=1)) >= 1e-6


def test_half_split_is_deterministic_and_covers_all_components():
    out = SM.shape_target(ROOT / 'assets' / 'behavior_graph_2018' / 'forward.npz')
    a = SM.half_split_components(out)
    b = SM.half_split_components(out)
    assert np.array_equal(a['item_arm'], b['item_arm'])
    assert set(np.unique(a['component_arm']).tolist()) <= {0, 1}
    for c in range(out['components']):
        idx = np.flatnonzero(out['component_labels'] == c)
        assert len(np.unique(a['item_arm'][idx])) == 1


def test_half_split_and_permuted_target_contracts():
    graph = ROOT / 'assets' / 'behavior_graph_2018' / 'forward.npz'
    info = SM.shape_target(graph)
    split = SM.half_split_components(info)
    assert set(np.unique(split['component_arm']).tolist()) <= {0, 1}
    assert np.all(split['item_arm'][info['valid']] >= 0)
    assert np.any(split['item_arm'] == 0) and np.any(split['item_arm'] == 1)
    perm = SM.permuted_u(info)
    for c in range(info['components']):
        idx = np.flatnonzero(info['component_labels'] == c)
        if idx.size > 1 and np.any(info['u'][idx] != 0.0):
            assert not np.array_equal(perm[idx], info['u'][idx])
            assert np.allclose(np.sort(perm[idx]), np.sort(info['u'][idx]))
    rng = np.random.default_rng(3)
    residual = rng.normal(size=(info['valid'].size, 32))
    delta = SM.delta_target(residual, info, u_override=perm).numpy()
    for c in range(info['components']):
        idx = np.flatnonzero(info['component_labels'] == c)
        if idx.size:
            assert np.max(np.abs(delta[idx].mean(axis=0))) < 1e-12


def test_uniform_curvature_short_circuit_has_no_constant_warning():
    import warnings
    a = sparse.csr_matrix(np.asarray([[0, 1], [1, 0]], dtype=np.float64))
    cal = {'adjacency': a, 'edges': np.asarray([[0, 1]], dtype=np.int64),
           'degree': np.asarray([1.0, 1.0]), 'orth': np.zeros(1),
           'weights': np.ones(1), 'scale': 0.0, 'n_edges': 1,
           'uniform_curvature': True}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        out = SM.shape_target(Path('/dev/null'), calibration=cal)
    assert out['uniform_curvature'] is True
    assert out['rho_w_degree'] == 0.0
    assert not any('ConstantInput' in type(w.message).__name__ for w in caught)


def test_conditional_metrics_are_per_arm():
    pred = np.asarray([[1, 2, 3], [1, 9, 3], [4, 5, 6]])
    target = np.asarray([[1, 2, 3], [1, 2, 4], [4, 5, 9]])
    arm = np.asarray([0, 0, 1])
    got = SM.conditional_metrics(pred, target, arm)
    assert got['true']['L2|L1'] == 0.5
    assert got['true']['L3|L2'] == 1.0
    assert got['permuted']['L2|L1'] == 1.0
    assert got['permuted']['L3|L2'] == 0.0


def test_arm_statistics_cover_true_and_permuted():
    info = SM.shape_target(ROOT / 'assets/behavior_graph_2018/forward.npz')
    split = SM.half_split_components(info)['item_arm']
    stats = SM.arm_statistics(info, split)
    assert stats['true']['items'] > 0 and stats['permuted']['items'] > 0
    assert stats['true']['items'] + stats['permuted']['items'] == int(info['valid'].sum())


def test_external_frozen_delta_is_constant_across_two_optimizer_steps():
    path = ROOT / 'results/research/issue1151/frozen_delta.npz'
    if not path.exists():
        pytest.skip('host-local frozen Delta is unavailable')
    z = np.load(path, allow_pickle=False)
    delta = torch.from_numpy(z['delta']).float()
    before = delta.clone()
    assert delta.requires_grad is False
    cfg = T._tokenizer_config()
    device = torch.device('cpu')
    phase1 = W.load_phase1(cfg, 768, device)
    trainable = W.load_trainable(cfg, 768, device)
    head = W.build_head(32).to(device)
    opt = torch.optim.AdamW(list(trainable.parameters()) + list(head.parameters()), lr=1e-3)
    x = torch.randn(8, 768)
    l1_before = trainable.rq.vq_layers[0].embed.weight.detach().clone()
    for _ in range(2):
        out = W.forward_v60(trainable, phase1, x)
        loss = torch.nn.functional.mse_loss(out['reconstructed'], x) + out['quant_loss']
        loss = loss + SM.shape_loss(head, out['residual'], delta[:8], torch.ones(8, dtype=torch.bool))
        opt.zero_grad(); loss.backward(); opt.step()
    assert torch.equal(before, delta)
    assert torch.equal(l1_before, trainable.rq.vq_layers[0].embed.weight.detach())


def test_direction_and_collapse_gates_on_frozen_target():
    path = ROOT / 'results/research/issue1151/frozen_delta.npz'
    if not path.exists():
        pytest.skip('host-local frozen Delta is unavailable')
    z = np.load(path, allow_pickle=False)
    delta = torch.from_numpy(z['delta']).float()
    valid = torch.from_numpy(z['valid'].astype(bool))
    cfg = T._tokenizer_config(); device = torch.device('cpu')
    phase1 = W.load_phase1(cfg, 768, device)
    trainable = W.load_trainable(cfg, 768, device)
    head = W.build_head(32).to(device)
    r0 = W.residual_stream(trainable, phase1, torch.from_numpy(np.load(ROOT / 'stage1_GeneEmbedding/output_2018/sentence_t5.npy').astype(np.float32)))
    cos = W.direction_cosine(head, r0, delta, valid)
    assert W.direction_gate(cos) is True
    assert W.direction_gate(0.95) is False
    assert W.direction_gate(-0.95) is False
    gate = W.collapse_gate(r0, r0, min_ratio=0.7)
    assert gate['pass'] is True
    collapsed = W.collapse_gate(0.5 * r0, r0, min_ratio=0.7)
    assert collapsed['pass'] is False
    assert collapsed['ratio'] < 0.7


def test_trainer_wires_collapse_and_absolute_direction_gate():
    source = (TREE / 'train_rqvae.py').read_text()
    assert 'W.collapse_gate' in source
    assert 'COLLAPSE:' in source
    assert 'W.direction_gate' in source
    assert 'abs(direction_cos)' in source


def test_single_card_accumulation_is_1024_times_4():
    assert T.BATCH_SIZE_PER_RANK == 1024
    assert T.GLOBAL_BATCH_SIZE == 4096
    assert T.accumulation_steps(1) == 4
    assert T.accumulation_steps(4) == 1


def test_export_adapter_preserves_phase1_l1_and_guard_rejects_plain_path():
    import v60_export as VX
    checkpoint = ROOT / 'results/stage2_RQ-VAE/_runs/stage2_87a13b832eca4cce953802efa8f08898/TIGER_2018_graphrecip_v60_shape_rq/result/rqvae_best.pth'
    sid = ROOT / 'results/stage2_RQ-VAE/_runs/stage2_87a13b832eca4cce953802efa8f08898/TIGER_2018_graphrecip_v60_shape_rq/result/item_sids.json'
    trainer_sid = sid.with_name('item_sids.trainer.json')
    if not checkpoint.is_file() or not trainer_sid.is_file():
        pytest.skip('host-local v60 checkpoint/SID is unavailable')
    cfg = T._tokenizer_config()
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)['state_dict']
    plain = T.RQVAE(cfg, in_dim=768)
    plain.load_state_dict(state)
    wrapper = VX.ExportRQVAE(cfg, in_dim=768)
    wrapper.load_state_dict(state)
    x = torch.from_numpy(np.load(ROOT / 'stage1_GeneEmbedding/output_2018/sentence_t5.npy').astype(np.float32))
    plain_tokens = plain.get_indices(x).numpy()
    wrapper_tokens = wrapper.get_indices(x).numpy()
    want = VX.phase1_l1()
    assert np.array_equal(wrapper_tokens[:, 0], want)
    assert int((plain_tokens[:, 0] != want).sum()) > 0
    with pytest.raises(RuntimeError, match='frozen-L1'):
        VX.assert_frozen_l1(plain_tokens)
    VX.assert_frozen_l1(wrapper_tokens)


def test_manifest_has_zero_stage2_changes_and_frozen_l1(tmp_path):
    import v60_export as VX
    trainer_sid = ROOT / 'results/stage2_RQ-VAE/_runs/stage2_87a13b832eca4cce953802efa8f08898/TIGER_2018_graphrecip_v60_shape_rq/result/item_sids.trainer.json'
    if not trainer_sid.is_file():
        pytest.skip('host-local trainer SID is unavailable')
    manifest = VX.write_manifest(tmp_path, trainer_sid, source_files=(TREE / 'train_rqvae.py',))
    assert manifest['stage2_changed'] == 0
    assert manifest['frozen_l1']['l1_mismatches'] == 0
    assert (tmp_path / 'STAGE2_MANIFEST.sha256').is_file()
