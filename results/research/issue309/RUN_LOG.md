# Issue #309 — RUN_LOG

## Freeze (2026-11-30)

* issue: #309 `Analysis: compare retained item relations and paired Stage3 hits across archived 2018 SIDs`
* body: `results/research/issue309/ISSUE_BODY.md`, sha `7a8489e087d2cdd9`
* INFRA_MODE = `FROZEN`; read-only: existing SIDs, per-sample predictions, evaluation records;
  no Stage2/Stage3 retraining.
* Cohort: the seven protocol-comparable 2018 models of #308 (the protocol-inconsistent eighth
  beh_rq/34480456 excluded). Predictions verified complete: 24,772 rows each; R@10 recomputed
  from the archived rank0.jsonl must equal the published test_recall@10 before use.
* Main contrast: beh_rq/dcb68899 (R@10 0.103585) vs brLH_rq (0.078274); the other five test
  replication. Hit = target_rank non-null in the archived top-10.

## Pre-registered analysis

* Per sample: anchor = history[-1], target = target. Classify by each SID's L1 prefix
  (shared/not) into both / high-only / low-only / neither; L2 prefix secondary. Report per class
  n, coverage, hit rates for both models, and the two one-sided hit counts; reconcile Σ class
  contributions to the R@10 difference.
* Paired uncertainty at the user level (bootstrap over users).
* Earlier-history sharing, co-occurrence strength and frequency strata: exploratory only.
* No causal attribution.

## Results

* Reconciliation: all seven recomputed R@10 equal the published values.
* Main L1: both 2,763 (H 0.4238 / L 0.3753, +0.005409), only-H 701 (+0.001413), only-L 768
  (+0.001453), neither 20,540 (H 0.0595 / L 0.0389, +0.017035); Σ = +0.025311 = ΔR@10.
  Bootstrap users CI [+0.022041, +0.028379].
* The advantage is not carried by retained relations (only-L 768 > only-H 701); 67 % of the
  difference sits in the neither-shared class; the direction replicates in all higher-R@10 models
  and flips for beh/2ad97bf6 (below brLH).
