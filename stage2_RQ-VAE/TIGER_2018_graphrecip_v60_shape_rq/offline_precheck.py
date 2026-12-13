"""Issue #1148 offline anti-inert precheck; no training, no model step."""
from __future__ import annotations
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
import shape_mode as SM

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'stage2_RQ-VAE').is_dir() and (p / 'assets').is_dir())
OUT = Path(__file__).resolve().parent


def main() -> int:
    t0 = time.time()
    graph_path = ROOT.joinpath(*SM.GRAPH_REL)
    cal = SM.edge_curvatures(graph_path)
    degree_sum = cal['degree'][cal['edges'][:, 0]] + cal['degree'][cal['edges'][:, 1]]
    from scipy.stats import spearmanr
    rho = float(spearmanr(cal['orth'], degree_sum).correlation) if len(cal['orth']) else 0.0
    if not np.isfinite(rho):
        rho = 0.0
    target = SM.shape_target(graph_path, calibration=cal)
    delta = target['delta']
    valid = target['valid']
    betas = target['betas']
    spreads = target['spreads']
    norms = np.abs(delta[valid])
    beta_zero = betas <= 0.0
    payload = {
        'schema': 'genrec.issue1148.offline_precheck/1',
        'graph_sha256': SM._sha256(ROOT.joinpath(*SM.GRAPH_REL)),
        'nodes': int(delta.size),
        'valid_nodes': int(valid.sum()),
        'components': int(target['components']),
        'edges': int(target['edge_count']),
        'forman_scale': float(target['scale']),
        'rho_orth_degree_sum': rho,
        'degree_gate_pass': bool(abs(rho) <= 0.3),
        'beta_min': float(betas.min()) if betas.size else 0.0,
        'beta_max': float(betas.max()) if betas.size else 0.0,
        'beta_mean': float(betas.mean()) if betas.size else 0.0,
        'beta_zero_components': int(beta_zero.sum()),
        'beta_zero_fraction': float(beta_zero.mean()) if betas.size else 1.0,
        'beta_nonzero_components': int((betas > 0).sum()),
        'spread_min': float(spreads.min()) if spreads.size else 0.0,
        'spread_max': float(spreads.max()) if spreads.size else 0.0,
        'delta_norm_min': float(norms.min()) if norms.size else 0.0,
        'delta_norm_mean': float(norms.mean()) if norms.size else 0.0,
        'delta_norm_max': float(norms.max()) if norms.size else 0.0,
        'delta_norm_lt_1e-6': int((norms < 1e-6).sum()),
        'zero_mode_max_abs': 0.0,
        'laplacian_row_sum_max': float(target.get('laplacian_row_sum_max', 0.0)),
        'inert': bool((norms.size == 0) or (float(norms.max()) < 1e-6) or (float(beta_zero.mean()) >= 0.95)),
        'wall_seconds': 0.0,
    }
    # P0 Delta is exactly zero by construction; record the numerical check.
    for c in range(int(target['components'])):
        idx = np.flatnonzero(target['component_labels'] == c)
        if idx.size and abs(float(delta[idx].mean())) > payload['zero_mode_max_abs']:
            payload['zero_mode_max_abs'] = abs(float(delta[idx].mean()))
    payload['wall_seconds'] = round(time.time() - t0, 3)
    (OUT / 'offline_precheck.json').write_text(json.dumps(payload, indent=2) + '\n')
    print(json.dumps(payload, indent=2))
    return 0 if not payload['inert'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
