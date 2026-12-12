# Issue #1121 contract - nonzero-mode curvature heat kernel

## Scope and mode

- `INFRA_MODE = FROZEN`: no public Infra, assets, Stage2/Stage3 entry points changed.
- Issue #1121 is first-stage only: implementation and unit tests; **no Stage2/SID/Stage3/Stage4/R2/training**.
- Copy source: `stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq`.
- Candidate: `stage2_RQ-VAE/TIGER_2018_graphrecip_v50_nonzeroheat_rq`.

## Frozen mathematics

For the frozen reciprocal graph `A` on the 2,052 valid nodes:

```
S = D^-1/2 A D^-1/2
L = I - S = U diag(lambda) U^T
kappa_mean = mean |kappa_ij|             (exact Ollivier W1)
t = exp(-kappa_mean)
ZERO_TOL = 1e-8
zero = {i: |lambda_i| <= ZERO_TOL}
g_i = 1                                   for i in zero
g_i = exp(-t * lambda_i)                  for i not in zero, lambda_i > 0
H_t = U diag(g) U^T
```

The active target uses the **top 64 nonzero modes** by heat weight
(`lambda` ascending), then rank 32; zero modes remain in `H_t` with weight
exactly 1 but are not selected as active target columns. This is the explicit
separation required by issue #1121: the v49 failure was selecting zero modes
as the top-64 subspace.

Inputs:

| name | path | sha256 |
|---|---|---|
| graph | `assets/behavior_graph_2018/undirected.npz` | `21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b` |
| items | `assets/behavior_graph_2018/item_ids.npy` | `bec0dd070b4eb480413c84feeb7ab914ebb07ce0df6a43bfa8855aecc6143cc5` |
| train | `results/stage0_build_parquet_2018/train.parquet` | `813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790` |
| metadata | `assets/behavior_graph_2018/metadata.json` | `7b6ccc7f6d78498aad8a269cddfd0b47bcd3467ffd9b211167c4352012c08fa2` |

## Shapes and tolerances

| object | shape / dtype | invariant |
|---|---|---|
| `values` | `(2052,) float64` | `zero` count 235; `nonzero` count 1817 |
| `vectors` | `(2052, 2052) float64` | `H_t` symmetric PSD |
| `weights` | `(2052,) float64` | zero exactly `1.0`; nonzero `>0`, finite, `<1` |
| selected active | `64` columns | all nonzero |
| `raw/coords` | `(9922, 32) float32` | valid rows 2052; rank 32 |
| `valid` | `(9922,) uint8` | 2052 ones |
| target file | `results/research/issue1121/target/motif_recip_nonzeroheat_coords.npz` | SHA recorded in identity |

## Boundaries

- No `W ⊙ K`, no graph/edge construction, no v46 lazy node, no v47/v48 SVD
  coefficient gain, no v49 zero-mode selection, no per-motif branch/table.
- No manifold-fluid `c/g`, no inference-time or Stage3 post-processing.
- `kappa_mean = 0` and `zero_gate=True` both load Phase 1 arrays bitwise.
