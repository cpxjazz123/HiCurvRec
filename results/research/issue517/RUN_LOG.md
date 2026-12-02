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

## Stage2 formal run (corrected dispatch)

- run `stage2_8b291751541e4685a847cc199ab87645`, four ranks, 1024/rank,
  global 4096, 1000 epochs, seed 42; smoke PASS.
- SID sha256 `7e1baa84fdbbc62e8a6d06af75de8b853fdca9466b900016165bd8196172df62`;
  occupancy `233/256/256`, collision `0.077807`, `l1_hard_er 12.877`;
  gate `allow=true`, quant `0.060806`, rank `4.324`.
- Curvature: `[-7e-5,-2.6e-3,-2.7e-3,-2.6e-3]` at 501, about `-0.09` at 550,
  `-0.36` at 750, `[-0.3726,-0.3066,-0.4467,-0.4382]` at 1000; bending angle
  mean `0.49-0.54` rad, max `~4.0`; audit `0.044212` / swap `+6.35e-5`.

## Stage3 and closure

- generation `Dec-03-2026_04-08-24`, 150/150 epochs, four ranks, beam 20;
  `R@5=0.07665913127724851`, `R@10=0.09607621508154368` (2,380 hits).
- paired: vs `base_rq` +287, vs `graphm3` −88, vs #513 +124, vs #507 +62,
  vs #505 +143, vs #509 +279, vs #511 +65, vs `graphwedge` −71,
  `graphm3w` −47, `graphm4` +74, `graphm34` +54, `graphffl` +76,
  `graphrecip` +248, R2 163 −170, R2 123 −186.
- first failures `12,212/7,988/1,335/857`; conditional `0.3640/0.7080/0.2648`;
  zero-hit `0.4930/0.8154/0.8693/0.9039`; `l1_hard_er=12.877`.
- Stage4 `PASS/archive_ready=true/issues=[]`; replay 13/13 PASS; R2 six-piece
  `r2:genrec/221/`.
- Outcome: H64/H65/H66 SUPPORTED, H60-H63 REFUTED (the earlier failures were
  the defective variant); Gyro-Linear route formally closed, stage two not
  started. See `VERDICT.md`.
