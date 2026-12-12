# Issue #1123 contract - component heat + active zero-mode mean

## Mode / scope

- `INFRA_MODE = FROZEN`; no public Infra, assets, Stage2/Stage3 entry changes.
- First stage only: implementation + unit tests; **no Stage2/SID/Stage3/Stage4/R2/training**.
- Source: `stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq`.
- Candidate: `stage2_RQ-VAE/TIGER_2018_graphrecip_v51_compheat_rq`.

## Frozen mathematics

Fixed reciprocal graph `A`; weak connected components `C` (235 measured); induced
`S_C=D_C^-1/2 A_C D_C^-1/2`, `L_C=I-S_C`.

```
Z          = Phase 1 32D coords (issue 956 target)
Z_C        = rows of Z for valid nodes in component C
mu_C       = mean_{i in C} Z_i
kappa_C    = mean |kappa_ij| over intra-component edges
beta_C     = kappa_C / (1 + kappa_C)
t          = exp(-kappa_mean_global)
H_t^C      = exp(-t L_C) Z_C
Z'_i       = (1-beta_C) mu_C + beta_C H_t^C[i]
```

Then `Z'` is rank 32 and standardized exactly like Phase 1 (`GC.standardize`),
with valid rows 2,052. Zero curvature (or `zero_gate=True`) loads the Phase 1
target bitwise. `beta_C = 0` is a valid identity: the active target is the
component mean (not zero).

## Inputs

| name | path | sha256 |
|---|---|---|
| graph | `assets/behavior_graph_2018/undirected.npz` | `21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b` |
| items | `assets/behavior_graph_2018/item_ids.npy` | `bec0dd070b4eb480413c84feeb7ab914ebb07ce0df6a43bfa8855aecc6143cc5` |
| train | `results/stage0_build_parquet_2018/train.parquet` | `813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790` |
| metadata | `assets/behavior_graph_2018/metadata.json` | `7b6ccc7f6d78498aad8a269cddfd0b47bcd3467ffd9b211167c4352012c08fa2` |
| Phase 1 target | `results/research/issue956/graphrecip_k64_base_coords.npz` | recorded by loader |

## Shapes / tolerances

| object | shape / dtype | invariant |
|---|---|---|
| components | 235 | sizes sum 2052 |
| `beta_C` | `(235,) float64` | `0 <= beta < 1`; min 0, max 1/3 |
| `H_t^C` | `(n_C,n_C)` | symmetric PSD finite |
| `Z'` / `raw` / `coords` | `(9922,32)` | valid 2052; rank 32 |
| target | `results/research/issue1123/target/motif_recip_compheat_coords.npz` | SHA in identity |

## Boundaries

- No `W ⊙ K`, no new graph edges/construction, no v49 all-zero-mode selection,
  no v50 global top-64, no v46/v47/v48 coefficient filters.
- No manifold/fluid `c/g`, per-motif lookup, inference-time or Stage3 postprocess.
- No gain/alpha/temperature/threshold/step-size tuning.
