# Issue #294 — RUN_LOG

## Freeze (2026-11-29)

* issue: #294 `Stage2: constrain L1 soft assignment consistency by conditional sectional curvature`
* body: `results/research/issue294/ISSUE_BODY.md`
* INFRA_MODE = `FROZEN` (no infra authorization in the issue).
* Training: **yes** — one candidate + the conditional-cooccurrence control + the within-cell shuffled
  control, each a full 2018/1000-epoch Stage2 run (the native baseline already exists: `beh_rq`, SID
  `a4aae887…`); Stage3 is not required by the acceptance (P/N/C on the same-checkpoint SIDs).

## Acceptance (frozen)

* M1 code path: the real training entry; the aux term's inputs, shapes, fallback and gradient routing
  (codebook frozen, encoder updated).
* M2 off switch: with the aux coefficient 0 the run reproduces the native baseline behaviour (the
  term contributes nothing; the forward/gradient identity is checked on a fixed batch).
* M3 calibration: temperature, tolerance range and coefficient frozen from the training data before
  the runs (no validation tuning); written to `CALIBRATION_294.json`.
* M4 activation: the trigger rate, the saturated/degenerate share, and a directed change of the
  curvature input changes the aux gradient.
* M5 evaluation: P/N/C on the #277 evaluator, 2018 population; candidate vs native (paired CI lower
  bound of ΔP > 0; ΔN, ΔC ≤ 0); candidate vs each matched control must also improve P significantly
  to support the curvature increment.
* M6 evidence: `results/research/issue294/` holds the calibration, candidate source hashes, SID and
  checkpoint hashes, metrics and VERDICT.

## Results

* Calibration: T 0.004693973809480667; bounds [0.3011900782585144, 0.6784560084342957];
  lambda 0.002151645952835679; coverage 68.26 %.
* Three 1000-epoch runs (aux from epoch 500): candidate SID `93415c67…` (collision 0.0451),
  cooc `ed60be77…`, shuffled `8cab00d4…`; native `a4aae887…`.
* Evaluation (24,772 rows; bootstrap 2,000): native P 0.153439 / N 0.007450 / C 0.046362;
  candidate 0.150654 / 0.007000 / 0.044850; cooc 0.151219 / 0.006818 / 0.049284;
  shuffled 0.149847 / 0.006674 / 0.046765.
  candidate vs native ΔP −0.002785 CI [−0.005732, +0.000001]; vs cooc −0.000565 ([−0.003431,
  +0.002220]); vs shuffled +0.000807 ([−0.001938, +0.003755]).
* Verdict: M1–M4 PASS (implementation/calibration/activation), M5 FAIL (primary and controls);
  the aux acts on the partition but not on P; indistinguishable from both controls.
