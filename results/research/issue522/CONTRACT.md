# Issue #522 contract — Forman-Ricci anchored hierarchical Gyro-Linear

## Mode
`FROZEN`. The issue authorizes a candidate mechanism and its dedicated tests; paths,
results, logging, SID export, DDP/launcher and frozen hyperparameters stay framework-owned.
Candidate: `stage2_RQ-VAE/TIGER_2018_graphm3_hiercurv_rq` (copy of `graphcoord/graphm3`).

## Frozen inputs
| asset | sha256 |
|---|---|
| `results/stage0_build_parquet_2018/train.parquet` | `813b24be...b978790` |
| `assets/behavior_graph_2018/undirected.npz` | `21307d05...5d6b3b` |
| `assets/behavior_graph_2018/item_ids.npy` | `d425d664...15712d` |
| `results/research/issue488/motif_tri_coords.npz` | `25cc820c...9c5ca1` |
| `results/research/issue522/motif_tri_ricci.npz` (new) | `d82b20e0...73750e` |

## Mechanism (fixed by the issue)
- `G = (A_triangle > 0)`; `F~(u,v) = (4 - d_u - d_v + 3 tri_G(u,v))/(d_u+d_v)`;
  `kappa_i = mean_v F~(i,v)`; valid = `d>0` and motif-coordinate valid; robust
  standardization (median / 1.4826·MAD, `1e-6` floor) mapped by `0.25·tanh`.
- `HierGyroLinear`: same weight `W` (32→32 head, 32→128 decoder) evaluated twice:
  `tau12·Geo(z12/tau12, W, c12) + tau3·Geo(q3/tau3, W, c3) + b`, `tau12=0.20`, `tau3=0.10`,
  `cmax=0.5`, `signed_geodesic`/quartic spherical compression reused from #517.
- `HierCurvField` (136 params): `alpha0(4)`, `W_kappa(4×32)`, `alpha3(4)`;
  `c12 = cmax·tanh(alpha0 + W_kappa zhat)` per sample, `c3 = cmax·tanh(alpha3)` global.
- `z12 = q1+q2`, `q3` are read from the RQ levels; `zhat = z12+q3`.
- `L_ricci = 0.1·Huber_0.1(mean_k c12_k, kappa_target)` on `zhat.detach()`; ramp
  `0 → 0.1` linearly over epochs 500→1000 (same ramp shape as the graph coordinate loss;
  the issue leaves the constant undetermined but below the main signal — 0.1 is fixed here).
- Curvature field optimizer: `lr = 5·LR = 5e-3`, `weight_decay=0`; gradients all-reduced.
- Cold epochs 1–500: `decoder/head` use `F.linear(z12+q3)` bitwise; warm epochs 501–1000:
  hierarchical warm path. `warm_Geo(c=0) ≙ linear` is additionally proven by test.
- Head: 32→32 `HierGyroLinear`, explicit Xavier (unchanged from #488); Ricci loss only
  updates the field (encoder gradient is `None`, tested).

## Stage3
T5 architecture, four cards, 150 epochs, seed 42, beam 20; same-run beam traces only.

## Acceptance
Stage2 four cards 1000 epochs, collision < 0.4, four-rank smoke `DDP_OK`; Stage3
`test_R@10` on 24,772 rows; Stage4 `verdict=PASS`, `archive_ready=true`; R2 archive.
