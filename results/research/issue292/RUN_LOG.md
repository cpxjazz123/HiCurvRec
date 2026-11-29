# Issue #292 — RUN_LOG

## Freeze (2026-11-29)

* issue: #292 `Stage2: use sectional curvature to resolve near-tied L1 code assignments`
* body: `results/research/issue292/ISSUE_BODY.md`
* INFRA_MODE = `FROZEN` (no infra authorization in the issue).
* Training: **no** — the mechanism re-exports the frozen `TIGER_2018_beh_rq` checkpoint's SID at the
  L1 selection stage only; the issue explicitly freezes training/encoder/codebooks/distance and asks
  for a checkpoint-bound re-export.
* Instrument: the #291 2018 protocol (evaluator `tools/issue252/layer_metrics.py`, valid.parquet
  2018, catalogue 9,922); the native control SID = the frozen exported SID `a4aae887…`.

## Acceptance list (frozen)

* K1 off switch: with the mechanism off, the re-export reproduces the frozen native SID bitwise.
* K2 synthetic: a constructed near-tie case changes as expected; beyond threshold keeps the native code.
* K3 frozen parameters: threshold τ and direction fixed from the training distribution before the
  evaluation; no gradients.
* K4 re-export: the full-catalogue candidate SID from the reloaded checkpoint; record checkpoint/SID
  hashes, the eligible count, the changed count, the gap distribution, the fallback rate.
* K5 directed intervention: changing the curvature input changes the expected selection; the off
  switch restores it.
* K6 primary: P vs the native control, paired anchor bootstrap, 95 % CI lower bound > 0; N and C
  point estimates not higher.
* K7 increment over controls: P vs the conditional-co-occurrence control and vs the within-cell
  shuffled-curvature control must also improve significantly.
* K8 reporting: P/N/C with CIs for every arm (native, candidate, co-occurrence, shuffled), quantisation
  error and per-level occupancy.
* K9 evidence in `results/research/issue292/`; close only on a comparable evaluation.

## Results

* Re-export identity: the frozen SID's triples reproduced bitwise; tau = P20 of the training gap
  distribution = 0.00136257; 1,985 eligible; changed candidate 178, shuffled 189, cooc 0.
* SIDs: native `116f5cec…`, candidate `fdf91ebb…`, shuffled `190cbd5d…`, cooc == native.
* Evaluation (24,772 rows; bootstrap 2,000): native P 0.153439 / N 0.007450 / C 0.046362;
  candidate P 0.152026 / N 0.007436 / C 0.045757; shuffled P 0.152067 / N 0.007457 / C 0.045858.
  ΔP candidate−native = −0.001413 CI [−0.002706, −0.000040]; candidate−shuffled ΔP = −0.000040
  CI [−0.001494, +0.001373].
* Verdict: K6 FAIL, K7 FAIL — the curvature rule is not distinguishable from the shuffled control
  and does not improve P; the 2018 behaviour baseline remains the frontier.
