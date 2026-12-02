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

## Engineering fault in the first Stage2 dispatch

- run `stage2_0a6d9405adac436f8553fe45a7a034cc` hung after epoch 1: the
  per-epoch rank-0 geometry sample called `model(...)`, whose VQ layers
  all-reduce their usage counts, so rank 0 waited for the other ranks inside
  a diagnostics-only forward.
- Fix: `sample_geometry()` wraps the sample pass with `_skip_ddp_reduce=True`
  on the VQ layers; regression test `test_rank0_diagnostics_skip_vq_collectives`.
- The stopped run produced no SID; the corrected dispatch is the formal run.

## Stage2 formal run (corrected)

- run `stage2_c09ffdc7bd2f47eaaa2502d9670df725`, four ranks, 1024/rank, global
  4096, 1000 epochs, seed 42; smoke entry PASS (256/252/250, collision
  0.069139), behavior graph NOT_APPLICABLE.
- SID sha256 `38db6a6f98ecc576816203ca946fcc94e9bddad0116794e9dfbf7117474055db`;
  occupancy `245/256/256`, collision `0.075892`; audit `0.045442` /
  swap Δ `+6.42e-5`.
- Curvature: cold 0 to epoch 500; `[-3.76e-5,-1.05e-5,-5.95e-5,+6.96e-5]` at
  638 and `[-4.87e-6,-3.13e-6,-1.06e-6,-3.28e-6]` at 1000; normalized radii
  mean `0.80-0.88`, max `5.6-7.4`; bending angle mean `~0.0015`.

## Stage3 and closure

- generation `Dec-03-2026_03-23-16`, 150/150 epochs, four ranks, beam 20;
  `R@5=0.07435814629420313`, `R@10=0.09107056353948006` (2,256 hits).
- paired: vs `base_rq` +163, vs `graphm3` −212, vs #505 +19, vs #507 −62,
  vs #509 +155, vs #511 −59, vs `graphwedge` −195, `graphm3w` −171,
  `graphm4` −50, `graphm34` −70, `graphffl` −48, `graphrecip` +124,
  R2 163 −294, R2 123 −310.
- first failures `12,460/7,829/1,398/829`; conditional `0.3641/0.6882/0.2687`;
  zero-hit `0.5030/0.8190/0.8755/0.9089`; `l1_hard_er=11.768`.
- Stage4 `PASS/archive_ready=true/issues=[]`; replay 13/13 PASS; R2 six-piece
  `r2:genrec/220/`.
- Outcome: H62/H63 SUPPORTED, H60/H61 REFUTED; stage-two cross-motif transfer
  not started. See `VERDICT.md`.
