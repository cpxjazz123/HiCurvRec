"""Issue #1148 offline anti-inert + L1 alignment precheck; inference only."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import shape_mode as SM
import v60_wiring as W
import train_rqvae as T

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'stage2_RQ-VAE').is_dir() and (p / 'assets').is_dir())
OUT = Path(__file__).resolve().parent
SID = ROOT / 'results/stage2_RQ-VAE/_runs/stage2_e470cad7baa2487290563e27dc69d40d/TIGER_2018_graphrecip_k64_base_rq/result/item_sids.json'
SID_SHA = '221404d6e4e086514173318cd3c78032fca3df120a3b2c793624f30e5df792e0'
EMB = ROOT / 'stage1_GeneEmbedding/output_2018/sentence_t5.npy'


def sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> int:
    t0 = time.time()
    if sha(SID) != SID_SHA:
        raise SystemExit('Phase-1 SID sha mismatch')
    graph_path = ROOT.joinpath(*SM.GRAPH_REL)
    info = SM.shape_target(graph_path)
    device = torch.device('cpu')
    config = T._tokenizer_config()
    phase1 = W.load_phase1(config, 768, device)
    trainable = W.load_trainable(config, 768, device)
    embeddings = torch.from_numpy(np.load(EMB, allow_pickle=False).astype(np.float32))
    residual = W.residual_stream(trainable, phase1, embeddings)
    q1, l1_tokens = W.frozen_l1(phase1, embeddings)
    # The authoritative projection is float64 so P0 Delta stays below 1e-12.
    delta = SM.delta_target(residual, info, item_ids=None, dtype=torch.float64).detach().numpy()
    norms = np.linalg.norm(delta, axis=1)
    beta_zero_fraction = float(np.mean(info['betas'] == 0.0)) if info['components'] else 1.0
    zero_mode = 0.0
    for c in range(info['components']):
        idx = np.flatnonzero(info['component_labels'] == c)
        if idx.size:
            zero_mode = max(zero_mode, float(np.max(np.abs(delta[idx].mean(axis=0)))))
    sid_payload = json.loads(SID.read_text())
    sid_l1 = np.asarray([int(sid_payload[str(i)][0]) for i in range(len(sid_payload))], dtype=np.int64)
    l1_equal = bool(np.array_equal(l1_tokens.cpu().numpy().astype(np.int64), sid_l1))
    active_items = int(np.sum(info['beta_item'] > 0))
    active_norm_items = int(np.sum(norms >= 1e-6))
    active_norm_valid = int(np.sum(norms[info['valid']] >= 1e-6))
    # Readout absorbability: solve the first trainer minibatch's global least
    # squares W* once; this is an offline fit, not a training step.
    train_ids = np.unique(pd.read_parquet(ROOT / 'results/stage0_build_parquet_2018/train.parquet')['target'].to_numpy(np.int64))
    batch_ids = train_ids[:min(int(T.BATCH_SIZE_PER_RANK), len(train_ids))]
    r_np = residual.detach().cpu().numpy()
    x = np.concatenate([r_np[batch_ids], np.ones((len(batch_ids), 1), dtype=r_np.dtype)], axis=1)
    coef, _, _, _ = np.linalg.lstsq(x, delta[batch_ids], rcond=None)
    pred = x @ coef
    denom = float(np.linalg.norm(delta[batch_ids]))
    first_non_absorbable = float(np.linalg.norm(delta[batch_ids] - pred)) / denom if denom > 0 else 0.0
    first_absorbability = 1.0 - first_non_absorbable
    delta_active = int(np.sum(norms[info['valid']] >= 1e-6))
    valid_n = int(info['valid'].sum())
    clip_fraction = 0.0
    if info['scale'] > 1e-12:
        z = np.asarray(info.get('orth', np.zeros(0)), dtype=np.float64)
    else:
        z = np.zeros(0)
    # clip tie fraction is computed from the edge weights' exponent argument.
    cal_orth = None
    if info['scale'] > 1e-12:
        # Reuse the signed weight source through a fresh edge-curvature pass.
        cal_orth = SM.edge_curvatures(graph_path)['orth'] / info['scale']
        clip_fraction = float(np.mean(np.abs(cal_orth) >= 3.0))
    fit_n = min(1024, valid_n)
    valid_residual = residual.detach().numpy()[info['valid']][:fit_n]
    valid_delta = delta[info['valid']][:fit_n]
    if fit_n and np.linalg.norm(valid_delta) > 0:
        w_star, *_ = np.linalg.lstsq(valid_residual, valid_delta, rcond=None)
        residual_ratio = float(np.linalg.norm(valid_delta - valid_residual @ w_star) / np.linalg.norm(valid_delta))
    else:
        residual_ratio = 1.0
    absorbability = 1.0 - residual_ratio
    non_absorbable_1024 = residual_ratio
    payload = {
        'schema': 'genrec.issue1150.offline_precheck/1',
        'graph_sha256': sha(graph_path),
        'phase1_checkpoint_sha256': W.PHASE1_SHA256,
        'phase1_checkpoint_path': str(W.PHASE1_CKPT),
        'phase1_checkpoint_relation': 'e470 Phase-1 checkpoint for SID 221404d6; distinct from the 5d6f/47f0ab77 prefix checkpoint',
        'phase1_sid_l1_column': 'authoritative sorted item order',
        'phase1_sid_sha256': SID_SHA,
        'nodes': int(info['valid'].size),
        'valid_nodes': int(info['valid'].sum()),
        'components': int(info['components']),
        'edges': int(info['edge_count']),
        'forman_scale': float(info['scale']),
        'rho_w_degree_sum': float(info['rho_w_degree']),
        'degree_gate_pass': bool(abs(info['rho_w_degree']) <= 0.3),
        'laplacian_row_sum_max': float(info['laplacian_row_sum_max']),
        'beta_min': float(info['betas'].min()) if info['betas'].size else 0.0,
        'beta_max': float(info['betas'].max()) if info['betas'].size else 0.0,
        'beta_mean': float(info['betas'].mean()) if info['betas'].size else 0.0,
        'beta_zero_components': int((info['betas'] == 0.0).sum()),
        'beta_zero_fraction': beta_zero_fraction,
        'beta_nonzero_components': int((info['betas'] > 0.0).sum()),
        'active_items': active_items,
        'active_item_fraction_valid': float(active_items / int(valid_n or 1)),
        'active_item_fraction_all': float(active_items / int(info['valid'].size or 1)),
        'delta_active_items': delta_active,
        'delta_active_fraction_valid': float(delta_active / int(valid_n or 1)),
        'delta_active_fraction_all': float(delta_active / int(info['valid'].size or 1)),
        'clip_tie_fraction': clip_fraction,
        'readout_least_squares_items': fit_n,
        'readout_first_minibatch_items': int(len(batch_ids)),
        'readout_first_minibatch_non_absorbable_ratio': first_non_absorbable,
        'readout_first_minibatch_absorbability': first_absorbability,
        'readout_1024_non_absorbable_ratio': non_absorbable_1024,
        'readout_1024_absorbability': absorbability,
        'non_absorbable_ratio_gate': 'first_minibatch',
        'non_absorbable_ratio_ge_0.10': bool(first_non_absorbable >= 0.10),
        'zero_mode_le_1e-12': bool(zero_mode <= 1e-12),
        'delta_norm_min': float(norms[info['valid']].min()) if info['valid'].any() else 0.0,
        'delta_norm_mean': float(norms[info['valid']].mean()) if info['valid'].any() else 0.0,
        'delta_norm_max': float(norms[info['valid']].max()) if info['valid'].any() else 0.0,
        'delta_norm_lt_1e-6': int((norms[info['valid']] < 1e-6).sum()),
        'zero_mode_max_abs': zero_mode,
        'l1_equal_to_phase1_sid': l1_equal,
        'l1_mismatches': int((l1_tokens.cpu().numpy().astype(np.int64) != sid_l1).sum()),
        'inert': bool((not info['valid'].any()) or (float(norms[info['valid']].max()) < 1e-6) or (beta_zero_fraction >= 0.95) or (first_non_absorbable < 0.10)),
        'wall_seconds': 0.0,
    }
    payload['status'] = 'PASS' if (not payload['inert'] and payload['degree_gate_pass'] and l1_equal and payload['non_absorbable_ratio_ge_0.10'] and payload['zero_mode_le_1e-12']) else 'FAIL'
    payload['wall_seconds'] = round(time.time() - t0, 3)
    (OUT / 'offline_precheck.json').write_text(json.dumps(payload, indent=2) + '\n')
    print(json.dumps(payload, indent=2))
    return 0 if payload['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
