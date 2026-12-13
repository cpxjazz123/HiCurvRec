"""Issue #1148 offline anti-inert + L1 alignment precheck; inference only."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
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
    delta = SM.delta_target(residual, info, item_ids=None).detach().numpy()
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
    payload = {
        'schema': 'genrec.issue1148.offline_precheck/1',
        'graph_sha256': sha(graph_path),
        'phase1_checkpoint_sha256': W.PHASE1_SHA256,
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
        'active_item_fraction': float(active_items / int(info['valid'].sum() or 1)),
        'delta_norm_min': float(norms[info['valid']].min()) if info['valid'].any() else 0.0,
        'delta_norm_mean': float(norms[info['valid']].mean()) if info['valid'].any() else 0.0,
        'delta_norm_max': float(norms[info['valid']].max()) if info['valid'].any() else 0.0,
        'delta_norm_lt_1e-6': int((norms[info['valid']] < 1e-6).sum()),
        'zero_mode_max_abs': zero_mode,
        'l1_equal_to_phase1_sid': l1_equal,
        'l1_mismatches': int((l1_tokens.cpu().numpy().astype(np.int64) != sid_l1).sum()),
        'inert': bool((not info['valid'].any()) or (float(norms[info['valid']].max()) < 1e-6) or (beta_zero_fraction >= 0.95)),
        'wall_seconds': 0.0,
    }
    payload['status'] = 'PASS' if (not payload['inert'] and payload['degree_gate_pass'] and l1_equal) else 'FAIL'
    payload['wall_seconds'] = round(time.time() - t0, 3)
    (OUT / 'offline_precheck.json').write_text(json.dumps(payload, indent=2) + '\n')
    print(json.dumps(payload, indent=2))
    return 0 if payload['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
