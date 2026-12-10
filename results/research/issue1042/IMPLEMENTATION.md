# Issue #1042 — U3 TR-CBT first segment

## Mechanism
Frozen Phase 1 target, graph, model, loss and SID export. Only the four 8-dim blocks of
the target coordinates are scaled by a trust-region temperature:

`kappa = ||c||/(||c||+C0)`, `d_k = c_k/(||c||+EPS)`,
`log s_k = clip(kappa*gamma*d_k, -L_MAX, L_MAX)`, `s_k = exp(log s_k)`;
`coords'[:,k*8:(k+1)*8] = coords[:,k*8:(k+1)*8] * s_k`;
`raw' = coords' * sd + mu`; `mu/sd/valid/item_ids` unchanged; digest recomputed.

Constants `C0=1.0, gamma=1.0, L_MAX=0.15, EPS=1e-12`; rule id
`curvature_block_temperature.trcbt.v1`. `c=0` or `gamma=0` returns the frozen arrays
including the content digest without touching them.

Procrustes definition: full Procrustes with the optimal global scale
`min_{c,Q} ||c A Q - B|| / ||B||`. Orthogonal-only Procrustes of a uniform block
scale `s` is `s-1 = e^{0.15}-1 = 0.1618 > 0.15` by construction, so the scale-free
definition is the only one consistent with the pre-registered `L_MAX=0.15`; both the
scale-free residual and the raw coordinate delta are reported.

## Targets
| motif | kappa | s_k | Procrustes (scale-free) | coords rel. delta |
|---|---:|---|---:|---:|
| m3 | 0.5063 | 1.1618, 1.1618, 1.1618, 1.1618 | 0.00000 | 0.1618 |
| ffl | 0.4935 | 1.1618, 1.1618, 1.1618, 1.1607 | 0.00043 | 0.1615 |
| wedge | 0.5367 | 0.8627, 1.1618, 1.1618, 1.1618 | 0.11767 | 0.1561 |
| m4 | 0.3780 | 1.0383, 1.1618, 1.0441, 1.1618 | 0.05467 | 0.1181 |
| recip | 0.6005 | 0.8607, 0.8607, 1.1618, 1.0769 | 0.13277 | 0.1331 |

All Procrustes residuals are ≤ 0.15; targets are recomputable (`raw = coords*sd+mu`) and
`GraphTarget` accepts them.

## Copy and wiring
Five trees copied from `graphcoord/<m>_rq`; only `ARM_NAME`, the TR-CBT target/identity
path and the identity SHA check changed. The old frozen-target SHA check was removed
because the trainer now intentionally consumes the TR-CBT target; `GraphTarget` still
validates hashes, digest and recomputability. `model/*.py` 20/20 byte-identical.

## Verification
- tests: m3 50, ffl 45, wedge 45, m4 47, recip 44 passed.
- `trcbt.py` SHA-256 `593e30aaf83068f456fdc401d32864062f0f23d5cf2519ca33749a4a47c2a29d` in all five; constants identical; no motif or
  previous-mechanism tokens.
- 1-step CPU/CUDA loads the TR-CBT target (`target_path` contains issue1042) and reaches
  10 optimizer steps with a positive graph loss; DDP gloo 4-rank and CUDA smokes PASS.
- No Stage2/SID/Stage3/Stage4 or formal run.
