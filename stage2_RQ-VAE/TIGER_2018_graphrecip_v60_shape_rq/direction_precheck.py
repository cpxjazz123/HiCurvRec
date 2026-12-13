"""Issue #1152: unified direction/collapse precheck on the frozen v60d target."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import shape_mode as SM
import v60_wiring as W
import train_rqvae as T

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'stage2_RQ-VAE').is_dir())
OUT = ROOT / 'results/research/issue1152'
TARGET = ROOT / 'results/research/issue1151/frozen_delta.npz'
EMB = ROOT / 'stage1_GeneEmbedding/output_2018/sentence_t5.npy'


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> int:
    device = torch.device('cpu')
    cfg = T._tokenizer_config()
    phase1 = W.load_phase1(cfg, 768, device)
    trainable = W.load_trainable(cfg, 768, device)
    embeddings = torch.from_numpy(np.load(EMB, allow_pickle=False).astype(np.float32))
    shape = SM.shape_target(ROOT / 'assets/behavior_graph_2018/forward.npz')

    z = np.load(TARGET, allow_pickle=False)
    delta_true = torch.from_numpy(z['delta']).to(device).to(torch.float64)
    delta_perm = torch.from_numpy(z['delta_perm']).to(device).to(torch.float64)
    arm = torch.from_numpy(SM.half_split_components(shape)['item_arm']).to(device).bool()
    selected = torch.where(arm[:, None], delta_perm, delta_true).detach()
    valid = torch.from_numpy(z['valid'].astype(bool)).to(device)

    z_live = trainable.encoder(embeddings)
    q1, _ = W.frozen_l1(phase1, embeddings)
    r0 = z_live - q1
    torch.manual_seed(int(T.SEED))
    head = W.build_head(32).to(device)
    direction_cos = W.direction_cosine(head, r0.detach(), selected.float(), valid)

    train_ids = np.unique(pd.read_parquet(ROOT / 'results/stage0_build_parquet_2018/train.parquet')['target'].to_numpy(np.int64))
    first = train_ids[:min(4096, len(train_ids))]
    r_np = r0.detach().double().numpy()
    d_np = selected.detach().double().numpy()
    valid_np = z['valid'].astype(bool)
    def ratio(ids):
        x = r_np[ids]
        y = d_np[ids]
        den = np.linalg.norm(y)
        coef, *_ = np.linalg.lstsq(x, y, rcond=None)
        return float(np.linalg.norm(y - x @ coef) / den) if den else 0.0
    first_ratio = ratio(first)
    valid_ids = np.flatnonzero(valid_np)[:1024]
    ratio_1024 = ratio(valid_ids)
    r0_mean = float(r0.detach().double().norm(dim=1)[valid].mean())
    p0 = float(np.max(np.abs(d_np[valid_np].mean(axis=0)))) if valid_np.any() else 0.0
    p0_f32 = float(np.max(np.abs(selected.float().cpu().numpy()[valid_np].mean(axis=0)))) if valid_np.any() else 0.0
    payload = {
        'schema': 'genrec.issue1152.direction_precheck/1',
        'target_sha256': _sha(TARGET),
        'graph_sha256': SM.GRAPH_SHA256,
        'phase1_checkpoint_sha256': W.PHASE1_SHA256,
        'direction_cos': direction_cos,
        'abs_direction_cos': abs(direction_cos),
        'abs_direction_cos_lt_0.9': bool(abs(direction_cos) < 0.9),
        'non_absorbable_first_4096': first_ratio,
        'non_absorbable_first_1024_valid': ratio_1024,
        'non_absorbable_ge_0.10': bool(first_ratio >= 0.10),
        'mean_r0_norm': r0_mean,
        'p0_delta_max_abs': p0,
        'p0_le_1e-12': bool(p0 <= 1e-12),
        'p0_delta_max_abs_float32': p0_f32,
        'collapse_threshold': 0.7 * r0_mean,
        'collapse_ratio': 0.7,
        'p0_float64': True,
        'status': 'PASS' if (abs(direction_cos) < 0.9 and first_ratio >= 0.10 and p0 <= 1e-12) else 'FAIL',
    }
    (OUT / 'direction_precheck.json').write_text(json.dumps(payload, indent=2) + '\n')
    print(json.dumps(payload, indent=2))
    return 0 if payload['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
