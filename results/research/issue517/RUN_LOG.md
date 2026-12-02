# Issue #517 run log

## Mode

`FROZEN`: candidate mechanism and its dedicated tests only. Candidate copies
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`.

## Inputs verified (sha256)

| asset | sha256 |
|---|---|
| `results/stage0_build_parquet_2018/train.parquet` | `813b24be…b978790` |
| `assets/behavior_graph_2018/undirected.npz` | `21307d05…5d6b3b` |
| `assets/behavior_graph_2018/item_ids.npy` | `d425d664…15712d` |
| `assets/behavior_graph_2018/metadata.json` | `7b6ccc7f…08fa2` |
| `results/research/issue488/motif_tri_coords.npz` | `25cc820c…19c5ca1` |

## Infra checkpoint 1 (start)

`results/research/issue517/infra_start.json`: 74 files, no missing seeds.

## Implementation and tests

- Candidate: copy of `graphcoord/TIGER_2018_graphm3_rq`; `gyrocurv.py` now uses
  the exact hyperbolic identity (u=15 split) with no radial compression and the
  quartic spherical compression; `GyroLinear.reset_parameters` matches
  `nn.Linear`; the trainer's xavier init covers `GyroLinear`; the head is
  xavier-initialized; `bank.state_dict()` is persisted; `sample_geometry`,
  per-batch curvatures, wd=0 and lr=5·LR are retained.
- `sign_probe.log`: **20/20** seeds recover `c<−0.15` for `c*=−0.3` and
  `c>+0.15` for `c*=+0.3`; `d(c)` is monotone on `[−0.45,+0.45]` including a
  norm-30 row.
- Suite: `53 passed` (`tests.log`, `tests_r3.log`, 58.75 s).
- Mutations A-D caught (`mutation_a..d.log`, `MUTATIONS.md`).
- Four-rank gloo: `DDP_OK world=4 loss=1.67535067 graph=0.00976304
  c=[0.004865,0.004895,0.004942,0.004962] alpha_grad=0.812293
  head_grad=0.119458` (`ddp_smoke.log`).

## Engineering fault in the first dispatch

- `stage2_64480e2d21cf45c794128d7b713f87b2` was refused at the smoke:
  `train_rqvae.py` still recorded `GY.COMPRESS_SCALE`, which #517 removed from
  `gyrocurv.py`; the single-epoch entry crashed before training.
- Fix: record `GY.BETA / GY.SPLIT_U / GY.EPS0` instead, plus a contract test for
  the frozen constants. No SID was produced; the next dispatch is the formal run.
