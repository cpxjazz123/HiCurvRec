# Issue #1144 report - v59c aligned signed pair-swap

## Result

**PREFIX_CHANNEL_CLOSED.** One offline pre-check; no training.

| item | value |
|---|---:|
| fit / eval items | 1,026 / 1,026 |
| graph edges / nodes | 3,578 / 2,052 |
| `rho(c,degree)` | 0.051238 |
| `eta` | 0.0676875188 |
| observed cut reduction | 0.002192 |
| reassigned | 38 / 1,026 = 0.037037 |
| global control max | 0.018031 |
| degree control max | 0.004948 |
| advantage | -0.015840 |
| pooled p | 0.784346 |
| Jaccard global / degree | 1.000000 / 1.000000 |
| degree distinct moved sets | 28 |

Gates: reassignment in window and degree controls nondegenerate pass; advantage,
p-value and Jaccard fail. No branch to a real run.

## D1/D2/D3

- D1: Hungarian center/label alignment; fit NN agreement `0.129630` vs random
  `0.003906`; 256 unique mapping entries.
- D2: marginal eta `0.0676875188`; reassignment inside `[0.03,0.10]`.
- D3: signed `c=exp(clip(z,-3,3))`; `|rho|=0.051238 <=0.3`; degree controls
  nondegenerate (28 distinct sets), so the 600/600 identity failure is gone.

## Boundaries

- Phase 1 target arrays unchanged; L2/L3 not touched.
- `model/*.py` 4/4: three files byte-identical, `utils.py` only adds
  `random_state=42`.
- Full tree tests **75 passed**; module tests **11 passed**.
- No Stage2/SID/Stage3/Stage4/R2/replay/training/tuning.
