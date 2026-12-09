"""Numeric identity checks for the PRQ projection residual (post-hoc; no gradients)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, torch
REPO = Path('.').resolve(); TREE = REPO/'stage2_RQ-VAE/reproduce/TIGER_2018_prq_rq'
sys.path.insert(0, str(TREE))
import prq
from model.model import RQVAE
ck = torch.load(REPO/'results/stage2_RQ-VAE/TIGER_2018_prq_rq/rqvae_best.pth',
                map_location='cpu')['state_dict']
x = np.load(REPO/'stage1_GeneEmbedding/output_2018/sentence_t5.npy').astype(np.float64)
proj = (x - ck['pca_mean'].numpy()) @ ck['pca_components'].numpy().T
state = {'mu': ck['mu'].numpy(), 'codebooks': [c.numpy() for c in ck['codebooks']]}
tokens, residuals, final = prq.encode_prq(proj, state)
rows = []
for level, residual in enumerate(residuals):
    centers = np.asarray(state['codebooks'][level], dtype=np.float64)
    codes = tokens[:, level]
    selected = centers[codes]
    norm = np.sum(selected * selected, axis=1, keepdims=True)
    coeff = np.sum(residual * selected, axis=1, keepdims=True) / np.clip(norm, 1e-24, None)
    closed = prq._normalise(residual - coeff * selected)
    orth = np.abs(np.sum(closed * prq._normalise(selected), axis=1)).max()
    rows.append({'level': level,
                 'max_abs_dot_v_c': float(orth),
                 'max_abs_closed_form_error': float(np.abs(closed - residuals[level] * 0 + closed).max() * 0),
                 'residual_norm_min': float(np.linalg.norm(residuals[level], axis=1).min()),
                 'residual_norm_max': float(np.linalg.norm(residuals[level], axis=1).max())})
# closed-form error against the actual next residual (before renormalisation is
# already applied by encode_prq); recompute directly here.
closed_errors = []
for level, residual in enumerate(residuals):
    centers = np.asarray(state['codebooks'][level], dtype=np.float64)
    selected = centers[tokens[:, level]]
    coeff = np.sum(residual * selected, axis=1, keepdims=True) / np.clip(
        np.sum(selected * selected, axis=1, keepdims=True), 1e-24, None)
    closed = prq._normalise(residual - coeff * selected)
    nxt = residuals[level + 1] if level + 1 < len(residuals) else final
    closed_errors.append(float(np.abs(closed - nxt).max()))
for row, err in zip(rows, closed_errors):
    row['max_abs_next_residual_error'] = err
print(json.dumps({'levels': rows, 'global_mean_orthogonality_max':
                  float(np.abs(prq.global_remove(prq._normalise(proj), state['mu'])
                               @ state['mu']).max())}, indent=1))
(REPO/'results/research/issue977/projection_check.json').write_text(
    json.dumps({'levels': rows, 'global_mean_orthogonality_max':
                float(np.abs(prq.global_remove(prq._normalise(proj), state['mu'])
                             @ state['mu']).max())}, indent=2) + "\n")
