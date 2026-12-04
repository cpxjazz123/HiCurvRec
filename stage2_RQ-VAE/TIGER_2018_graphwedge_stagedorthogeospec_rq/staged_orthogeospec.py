"""Issue #606: full-32-d orthogonal manifold residual and staged injection."""
from __future__ import annotations
import numpy as np

def orthogonal_manifold_residual(raw_man, spec_coords, valid, prefix_dims=32, iters=6):
    raw = np.asarray(raw_man, dtype=np.float64)
    spec = np.asarray(spec_coords, dtype=np.float64)
    mask = np.asarray(valid, dtype=bool)
    if raw.ndim != 2 or spec.shape[0] != raw.shape[0] or mask.shape != (raw.shape[0],):
        raise ValueError("manifold/spec/valid shape mismatch")
    if spec.shape[1] < prefix_dims:
        raise ValueError("spec coordinates are shorter than the prefix")
    z = np.zeros_like(raw)
    x = raw[mask]
    mu, sd = x.mean(axis=0), x.std(axis=0)
    live = sd >= 1e-6
    z[mask] = np.divide(x - mu, sd, out=np.zeros_like(x), where=live)
    u = spec[mask, :prefix_dims]
    q = np.linalg.qr(u, mode="reduced")[0]
    r = z[mask] - q @ (q.T @ z[mask])
    eta = float((r * r).sum() / max((z[mask] * z[mask]).sum(), 1e-30))
    for _ in range(iters):
        mu, sd = r.mean(axis=0), r.std(axis=0)
        c = np.divide(r - mu, sd, out=np.zeros_like(r), where=sd >= 1e-6)
        c = c - q @ (q.T @ c)
        r = c
    y = np.zeros_like(z); y[mask] = r
    raw_corr = float(np.abs(q.T @ r).max())
    return y.astype(np.float32), {"eta_orth_32": eta, "orth_max_corr_32": raw_corr,
                                  "orth_active_cols": int(np.count_nonzero(np.abs(r).max(0) > 0))}

def gating(curvatures, eta_orth):
    kappa = float(min(1.0, np.abs(np.asarray(curvatures, dtype=np.float64)).max()))
    return kappa, kappa * float(eta_orth)

def orth_weight(epoch, epoch_weight, lambda_man, start_epoch=750, total_epochs=1000):
    ramp = min(1.0, max(0.0, (float(epoch) - start_epoch) / float(total_epochs - start_epoch)))
    return float(epoch_weight) * float(lambda_man) * ramp, ramp
