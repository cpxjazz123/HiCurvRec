# Issue #513 run log

## Mode

`FROZEN`: candidate mechanism and its dedicated tests only. Candidate is a
file-for-file copy of `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`.

## Inputs verified (sha256)

| asset | sha256 |
|---|---|
| `results/stage0_build_parquet_2018/train.parquet` | `813b24be…b978790` |
| `assets/behavior_graph_2018/undirected.npz` | `21307d05…5d6b3b` |
| `assets/behavior_graph_2018/item_ids.npy` | `d425d664…15712d` |
| `assets/behavior_graph_2018/metadata.json` | `7b6ccc7f…08fa2` |
| `results/research/issue488/motif_tri_coords.npz` | `25cc820c…19c5ca1` |

## Infra checkpoint 1 (start)

`results/research/issue513/infra_start.json`: 74 files, no missing seeds.

## Implementation and tests

- Candidate: copy of `graphcoord/TIGER_2018_graphm3_rq`; added `gyrocurv.py`,
  `gyro_reference.py`, `scripts/sign_probe.py`, two test files; modified
  `model/model.py` and `train_rqvae.py`.
- Suite: `52 passed` (`tests.log` / `tests_r4.log`).
- Mutations A-D caught (`mutation_a..d.log`, `MUTATIONS.md`).
- Four-rank gloo, cold + two warm mini-batches:
  `DDP_OK world=4 loss=1.70625353 graph=0.01282751
  c=[0.004625,-0.000893,-0.004366,0.004483] alpha_grad=1.10248
  head_grad=0.175173`; all-gather equality passed (`ddp_smoke.log`).

## Spec-level finding on the required sign test

The issue requires `c*=+/-0.3` synthetic targets to be recovered with the
correct sign from `alpha=0`. A 20-seed scan (`sign_probe.log`) gives
**0/20 cases with both signs correct**: every negative-curvature target
converges to a positive `c` (about `+0.165`), because `d(c)` is U-shaped:
the even compression `a(c)=c^2/sqrt(c^2+eps^2)` with `eps=1e-4` has
`a'(c) ~ 2c/eps`, which is not negligible in the `(1e-5, 1e-4)` window and
dominates the signed Taylor term. The positive target behaves correctly.
`test_finite_curvature_sign_recovery_is_not_identifiable` pins this outcome;
the local `alpha=0` derivative test passes. This is recorded as H63
(SUPPORTED): the issue's finite-curvature sign-identifiability claim is false
for the stated constants. The real multi-channel losses still move alpha
(DDP smoke), so the formal run proceeds under `FROZEN` with the defect
documented rather than silently claiming the unit test passed.
