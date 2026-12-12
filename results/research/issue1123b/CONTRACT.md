# Issue #1123b contract - symmetric zero-mode-preserving component heat

## Mode / scope

- `INFRA_MODE = FROZEN`; no public Infra, assets, Stage2/Stage3 entry changes.
- First stage only: target + unit tests + evidence; **no Stage2/SID/Stage3/Stage4/R2/replay/training**.
- Source: `stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq`.
- Candidate: `stage2_RQ-VAE/TIGER_2018_graphrecip_v51b_zeromode_rq`.

## Frozen mathematics

For each weak component `C` of the fixed reciprocal graph:

```
A_C fixed
d_i = sum_j A[i,j]                    (induced component degree)
S_C = D_C^-1/2 A_C D_C^-1/2
L_C = I - S_C
v_C = D_C^1/2 1_C / sqrt(V_C),  V_C = sum_{i in C} d_i
P0_C = v_C v_C^T
beta_C = mean_{e in C}|kappa_e| / (1 + mean_{e in C}|kappa_e|)
t = exp(-kappa_mean_global)
Z'_C = (1-beta_C) Z_C + beta_C exp(-t L_C) Z_C
```

The zero-mode projection satisfies `P0_C Z'_C = P0_C Z_C` before
standardization; `beta_C=0` is Phase 1 bitwise. The target then uses the same
Phase 1 `standardize` -> rank 32, valid 2,052. Global `kappa=0` loads Phase 1.

## Invariants

| item | requirement |
|---|---|
| components | 235, sizes sum 2,052 |
| `beta_C` | `0 <= beta < 1`; min 0, max 1/3 |
| `H_t^C` | symmetric, PSD, finite |
| `P0` error before standardize | `< 1e-10` |
| `P0` error after standardize | recorded; must be `< 1e-10` |
| target | `(9922,32)`, valid 2,052, rank 32 |
| target identity | committed JSON; npz SHA/digest recorded |
| graph/model | A/L hashes unchanged; model 4/4; codebook 256 |

## Boundaries

- No uniform `mu_C` anchor; zero modes are `D^{1/2}1`, not constants.
- No `W ⊙ K`, no edge creation, no graph construction, no random-walk switch.
- No gain/alpha/temperature/threshold/top-k/step-size tuning.
- No Stage2/SID/Stage3/Stage4/R2/replay/training.
