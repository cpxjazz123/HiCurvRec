# Issue #758 report — remove binary negative-curvature switch from v6

## Defect
`geokernel_v6_m3.py` used `decay = 1.0 if negative_mass > 0.0 else 0.0`. This made the decay branch a step function at the curvature sign: a `+1e-12 → −1e-12` perturbation jumped the exponent by `4.5·g`. It also forced graphm3 into enhancement-only (`damped_share=0`, `K_min=1`), falling back to the forbidden "negative curvature alone decays" split.

## Fix
Removed the gate. The kernel is now continuous and sign-independent:
- `p = max(softplus(z)−ln2, 0)`, `n = softplus(−z)−ln2`;
- `f = 0.5·tanh(p/0.5) − 4.5·tanh(n/4.5)`;
- `K = exp(g·f)`.
`negative_mass` remains in the target identity as a diagnostic only, never as a branch condition. The `q50` centring and stable SVD are unchanged.

## Resulting graphm3 target
| item | value |
|---|---:|
| target SHA-256 | `2a87d27a05bb660ff5c88e44f576b99f2d05fd3761b393794dcf84fb87d7fb4e` |
| valid nodes | 7,852 |
| kernel min / mean / max | `0.484738 / 0.965176 / 1.197542` |
| enhanced / damped | `47.6058% / 52.3942%` |
| negative mass | `0.0` (diagnostic only) |

## Verification
- **50 tests passed**.
- New continuity test: `max |K(c=+1e-6) − K(c=−1e-6)| < 1e-5`.
- All-positive graphm3 now has both `enhanced_share>0` and `damped_share>0`.
- Zero-curvature branch still bit-identical to `graphm3.build_arrays`.
- `model/*.py` zero diff.
- Four-rank DDP kernel-target smoke: `DDP_OK world=4 loss=1.63435745 coord=0.01187945`.

No Stage2, SID export/admission, Stage3, or Stage4 was run. Ready for re-audit and a separate second-stage authorization.
