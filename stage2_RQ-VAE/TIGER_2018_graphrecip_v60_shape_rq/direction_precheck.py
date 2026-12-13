"""Issue #1151: direction/collapse precheck on the external frozen Delta."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import shape_mode as SM
import v60_wiring as W
import train_rqvae as T

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'stage2_RQ-VAE').is_dir())
OUT = ROOT / 'results/research/issue1151'
TARGET = OUT / 'frozen_delta.npz'
EMB = ROOT / 'stage1_GeneEmbedding/output_2018/sentence_t5.npy'


def main() -> int:
    device = torch.device('cpu')
    cfg = T._tokenizer_config()
    phase1 = W.load_phase1(cfg, 768, device)
    trainable = W.load_trainable(cfg, 768, device)
    embeddings = torch.from_numpy(np.load(EMB, allow_pickle=False).astype(np.float32))
    shape = SM.shape_target(ROOT / 'assets/behavior_graph_2018/forward.npz')
    z = np.load(TARGET, allow_pickle=False)
    delta = torch.from_numpy(z['delta']).to(device).to(torch.float64)
    valid = torch.from_numpy(z['valid'].astype(bool)).to(device)
    # r0 with a live gradient for the direction test; q1 stays frozen.
    z_live = trainable.encoder(embeddings)
    q1, _ = W.frozen_l1(phase1, embeddings)
    r0 = z_live - q1
    head = W.build_head(32).to(device)
    loss = SM.shape_loss(head, r0, delta, valid, weight=1.0)
    grad = torch.autograd.grad(loss, r0)[0]
    # Direction cosine, averaged per valid item.
    g = grad[valid].detach().double()
    r = r0[valid].detach().double()
    cos = float(((g * (-r)).sum(dim=1) / (g.norm(dim=1) * r.norm(dim=1) + 1e-12)).mean())
    # Frozen-target non-absorbable ratio, first 4096 item ids and first 1024 valid rows.
    train_ids = np.unique(__import__('pandas').read_parquet(ROOT / 'results/stage0_build_parquet_2018/train.parquet')['target'].to_numpy(np.int64))
    first = train_ids[:min(4096, len(train_ids))]
    r_np = r0.detach().double().numpy()
    d_np = delta.detach().numpy()
    def ratio(ids):
        x = r_np[ids]
        y = d_np[ids]
        den = np.linalg.norm(y)
        coef, *_ = np.linalg.lstsq(x, y, rcond=None)
        return float(np.linalg.norm(y - x @ coef) / den) if den else 0.0
    first_ratio = ratio(first)
    valid_ids = np.flatnonzero(z['valid'].astype(bool))[:1024]
    ratio_1024 = ratio(valid_ids)
    r0_mean = float(r0.detach().double().norm(dim=1)[valid].mean())
    p0 = float(np.max(np.abs(d_np[valid.numpy()].mean(axis=0)))) if bool(valid.any()) else 0.0
    payload = {
        'schema': 'genrec.issue1151.direction_precheck/1',
        'target_sha256': hashlib.sha256(Path(TARGET).read_bytes()).hexdigest(),
        'graph_sha256': SM.GRAPH_SHA256,
        'phase1_checkpoint_sha256': W.PHASE1_SHA256,
        'direction_cos': cos,
        'direction_cos_lt_0.9': bool(cos < 0.9),
        'non_absorbable_first_4096': first_ratio,
        'non_absorbable_first_1024_valid': ratio_1024,
        'non_absorbable_ge_0.10': bool(first_ratio >= 0.10),
        'mean_r0_norm': r0_mean,
        'p0_delta_max_abs': p0,
        'p0_le_1e-12': bool(p0 <= 1e-12),
        'collapse_threshold': 0.7 * r0_mean,
        'collapse_ratio': 0.7,
        'p0_float64': True,
        'status': 'PASS' if (cos < 0.9 and first_ratio >= 0.10 and p0 <= 1e-12) else 'FAIL',
    }
    (OUT / 'direction_precheck.json').write_text(json.dumps(payload, indent=2) + '\n')
    print(json.dumps(payload, indent=2))
    return 0 if payload['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
