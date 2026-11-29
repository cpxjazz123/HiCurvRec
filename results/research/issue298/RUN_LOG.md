# Issue #298 — RUN_LOG

## Freeze (2026-11-29)

* issue: #298 `Stage2: add an independent local-topology contrastive branch with native sampling preserved`
* body: `results/research/issue298/ISSUE_BODY.md`, sha `c540f2a711b42b24…` (2,097 chars)
* INFRA_MODE = `FROZEN`; framework, dataset (2018) and budget (1000 epochs) fixed; Stage3 forbidden.
* Training: **yes** — two new Stage2 runs (the topology-role branch arm and the curvature
  branch arm); the native baseline is the existing `beh_rq` run (SID a4aae887…, 2018/1000, seed 42).

## Mechanism

Keep the native positives/negatives, the sampling rules/order, the native contrastive and the
gradient paths unchanged. Add one **independent branch**: for the same anchors, extra candidates
drawn from the training graph's local topology (directed closed triangles, open wedges, chains,
their roles and directions), a separate sampler stream and its own softmax denominator; a CE with
the branch coefficient frozen from the gradient budget. Two arms differ only by the branch's
candidate scoring: topology role/direction (arm T) versus the conditional curvature percentile
within the same structure (arm K). The direction of the pos/neg rule is validated on the in-training
time hold-out; the extra negatives are limited to the protocol's legal pool and exclude known
positive edges; unobserved relations alone never become negative labels.

## Acceptance (frozen)

* P1 the coefficient-zero identity: on a fixed batch the native loss and gradients are reproduced
  bitwise; the branch is off.
* P2 the branch's real path: shapes, sample legality, the own denominator, the directed
  intervention (changing one candidate score changes only its branch logit/weight/gradient).
* P3 the hold-out direction: the topology rule's pos/neg direction validated in the time hold-out;
  insufficient evidence → report not-supported (no training admission).
* P4 downstream: P/N/C on the same checkpoint SID (#277 evaluator, 2018 population, 24,772 rows):
  arm T vs the native, arm K vs arm T; each gain requires the paired CI lower bound > 0 and N/C
  not risen vs its corresponding control.
* P5 evidence in `results/research/issue298/`; close on a comparable evaluation.

## Result: direction hold-out gate NOT met

* Roles (early graph, late persistence): triangle 48,062 pairs / 3,801 persisted (7.91 %); wedge
  58,484 / 548 (0.94 %); chain 555 / 8 (1.44 %).
* Role direction AUC (triangle vs chain) 0.5323, 95 % CI [0.5266, 0.5368] — CI above 0.5 but below
  the frozen 0.55 threshold → gate FAIL.
* Curvature within wedge: 23,024 pairs (375 persisted), AUC_high 0.4993, CI [0.4702, 0.5296] — no
  increment.
* The training admission is not taken; the downstream is not tested (issue §3).
