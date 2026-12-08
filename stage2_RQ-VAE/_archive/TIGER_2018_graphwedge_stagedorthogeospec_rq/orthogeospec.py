"""Issue #604: orthogonal-complement manifold target with live dual heads."""
from __future__ import annotations
import numpy as np

def orthogonal_manifold_residual(raw_man, spec_coords, valid, prefix_dims=16, iters=4):
    raw = np.asarray(raw_man, dtype=np.float64)
    spec = np.asarray(spec_coords, dtype=np.float64)
    mask = np.asarray(valid, dtype=bool)
    if raw.ndim != 2 or spec.shape[0] != raw.shape[0] or mask.shape != (raw.shape[0],):
        raise ValueError("manifold/spec/valid shape mismatch")
    if spec.shape[1] < prefix_dims:
        raise ValueError("spec coordinates are shorter than the prefix")
    z = np.zeros_like(raw)
    x = raw[mask]
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    live = sd >= 1e-6
    z[mask] = np.divide(x - mu, sd, out=np.zeros_like(x), where=live)
    u = spec[mask, :prefix_dims]
    r = z[mask] - u @ np.linalg.lstsq(u, z[mask], rcond=None)[0]
    eta = float((r * r).sum() / max((z[mask] * z[mask]).sum(), 1e-30))
    y = np.zeros_like(z)
    for _ in range(iters):
        mu = r.mean(axis=0)
        sd = r.std(axis=0)
        live = sd >= 1e-6
        c = np.divide(r - mu, sd, out=np.zeros_like(r), where=live)
        c[:, ~live] = 0.0
        c = c - u @ np.linalg.lstsq(u, c, rcond=None)[0]
        r = c
    y[mask] = r
    denom = max(np.abs(y[mask]).max(), 1.0)
    corr = float(np.abs(u.T @ y[mask]).max() / (np.sqrt((u*u).sum(0)[:,None].max() * (y[mask]*y[mask]).sum() + 1e-30)))
    return y.astype(np.float32), {"eta_orth": eta, "orth_max_corr": corr,
                                  "orth_active_cols": int(np.count_nonzero(np.abs(y[mask]).max(0) > 0))}

def gating(curvatures, eta_orth):
    kappa = float(min(1.0, np.abs(np.asarray(curvatures, dtype=np.float64)).max()))
    return kappa, kappa * float(eta_orth)
