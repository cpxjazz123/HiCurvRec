# Issue #296 — RUN_LOG

## Freeze (2026-11-29)

* issue: #296 `Stage2: initialize the L1 codebook with conditional sectional curvature`
* body: `results/research/issue296/ISSUE_BODY.md`, sha `e25fa7512f6b9207…` (2,223 chars)
* INFRA_MODE = `FROZEN`; training: **yes** — three 2018/1000-epoch runs (curvature /
  co-occurrence / shuffled controls) against the existing native baseline (`beh_rq`).

## Pre-registered constants (no tuning)

* movement ratio rho = 0.25; minimum supported items per bucket = 3;
* per-item score = the mean conditional percentile over its same-bucket training neighbours;
* executed once, after the native init; only the L1 codebook is touched.

## Acceptance (frozen)

* O1 the off switch reproduces the native init bitwise; L2/L3 unchanged; the training gradient path
  unchanged (the init runs under torch.no_grad).
* O2 activation: the initial movement, the final codebook and the full assignment/occupancy are
  audited after reload; the same-seed no-mechanism ablation is the native baseline.
* O3 downstream: P vs the native baseline and vs each control with a paired 95 % CI lower bound > 0;
  N and C vs native not risen (#277 evaluator, 2018 population).
* O4 evidence in `results/research/issue296/`; close on a comparable evaluation.
