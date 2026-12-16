"""Issue #1151: build the external frozen Delta target once (no training)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import shape_mode as SM
import v60_wiring as W

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'stage2_RQ-VAE').is_dir())
OUT = ROOT / 'results/research/issue1151'
TARGET = OUT / 'frozen_delta.npz'
EMB = ROOT / 'stage1_GeneEmbedding/output_2018/sentence_t5.npy'


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build() -> dict:
    device = torch.device('cpu')
    config = __import__('train_rqvae')._tokenizer_config()
    phase1 = W.load_phase1(config, 768, device)
    trainable = W.load_trainable(config, 768, device)
    embeddings = torch.from_numpy(np.load(EMB, allow_pickle=False).astype(np.float32))
    shape = SM.shape_target(ROOT / 'assets/behavior_graph_2018/forward.npz')
    r0 = W.residual_stream(trainable, phase1, embeddings)
    delta = SM.delta_target(r0, shape, dtype=torch.float64).cpu().numpy()
    perm_u = SM.permuted_u(shape)
    delta_perm = SM.delta_target(r0, shape, dtype=torch.float64, u_override=perm_u).cpu().numpy()
    valid = np.asarray(shape['valid'], dtype=np.uint8)
    valid_mask = valid.astype(bool)
    r_norm = np.linalg.norm(r0.cpu().numpy(), axis=1)
    payload = {
        'schema': 'genrec.issue1151.frozen_delta/1',
        'graph_sha256': SM.GRAPH_SHA256,
        'phase1_checkpoint_sha256': W.PHASE1_SHA256,
        'phase1_sid_sha256': '221404d6e4e086514173318cd3c78032fca3df120a3b2c793624f30e5df792e0',
        'valid_nodes': int(valid.sum()),
        'mean_r0_norm': float(r_norm[valid_mask].mean()) if valid_mask.any() else 0.0,
        'delta_norm_max': float(np.linalg.norm(delta[valid_mask], axis=1).max()) if valid_mask.any() else 0.0,
        'p0_delta_max_abs': float(np.max(np.abs(delta[valid_mask].mean(axis=0)))) if valid_mask.any() else 0.0,
        'frozen': True,
        'note': 'built once from frozen Phase-1 encoder; training reuses this target',
    }
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(TARGET, delta=delta.astype(np.float64), delta_perm=delta_perm.astype(np.float64),
             valid=valid, metadata=np.asarray(json.dumps(payload, sort_keys=True)))
    payload['target_path'] = str(TARGET)
    payload['target_sha256'] = _sha(TARGET)
    (OUT / 'frozen_delta_manifest.json').write_text(json.dumps(payload, indent=2) + '\n')
    return payload


if __name__ == '__main__':
    print(json.dumps(build(), indent=2))
