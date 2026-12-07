# Issue #822 contract (authorized run; mechanism frozen)

Arm: `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v18_rq`.
Locked implementation: `5c49b1aa7d` (code commit `c0a6a67a7a`).
Infra mode: **FROZEN** — pipeline run only.

## Frozen inputs

| item | value |
|---|---|
| target | `results/research/issue820/graphffl_geokernel_v18_coords.npz` sha256 `218fe7c174a8ebb25594153c1e18b17837a1b8e3b9970bba93b51bc9bf267677` |
| calibration | `results/research/issue600/motif_ffl_curvdiff_coords.npz` sha256 `ca2eca4b…` |
| model files | `model/{__init__,layers,model,utils}.py` byte-identical to copy source |

## Frozen protocol

- Stage2: 4 GPU DDP, world 4, per-rank 1024, accum 1, global 4096, 1000 epochs, seed 42,
  KMeans `random_state=42`, no early stop.
- Stage3: 4-card DDP, per-rank 1024 (global 4096), 150 epochs, seed 42, beam 20,
  `NO_EVAL=True`, `SKIP_TEST=False`, in-test trace, `rank_mismatches=0`.
- No tuning, no multi-seed, no ablation.

## Decision rule

| prediction | decision |
|---|---|
| C2 kernel audit | recomputed kernel distribution equals the issue-820 identity (`max_abs_drift = 0.0`) |
| C3 gate | `sid_quality.allow = true` (collision `< 0.40`) |
| C6 primary | `hits@10 > 2,279.00` (#700 three-run mean; strict) |
| C6 secondary | `test_R@10 > 0.065`; paired `hits@10` vs #683 `2,321`, #774 `2,437`, base_rq `2,093`, R2 163 `2,550`, R2 123 `2,566` |
| five-motif | graphffl v18 completes the five-motif summary (wedge/m4/m3/recip/ffl) |

Metric outcomes are valid experimental results; a negative result closes the issue with a
negative VERDICT, not a rerun. The mechanism is never modified.
