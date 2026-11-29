# Issue #300 — RUN_LOG

## Freeze (2026-11-29)

* issue: #300 `Stage2: directly test triangle-selected extra positives against matched co-occurrence`
* body: `results/research/issue300/ISSUE_BODY.md`, sha `f1678297597c7cf0`
* INFRA_MODE = `FROZEN`; the current framework; the 2018 dataset; Stage2 only; Stage3 forbidden.
* Training: **yes** — the two branch arms (co-occurrence selection, triangle-preferred selection) at
  1000 epochs each; the native baseline is the existing `beh_rq` run. The offline persistence
  statistic is diagnostic only and is **not** a training admission condition (the issue's rule).

## Mechanism (frozen)

Native positives/negatives, sampling order, the native loss and the gradient paths unchanged. One
additional independent contrastive branch (its own sampler stream and softmax denominator): for each
anchor, K = 4 extra positives and N = 4 extra negatives (shared item by item across the two arms);
the two arms differ only in the extra-positive selection rule inside the matched co-occurrence
stratum (co-occurrence order vs triangle-first). Both tables come from the training graph only; the
segment rules from #299 (count desc, then degree/CN closeness; the triangle-first tie-break).

## Acceptance (frozen)

* Q1 the coefficient-zero identity: on a fixed batch the native loss and gradients are reproduced;
  the branch contributes nothing.
* Q2 the branch's real path: shapes, sample legality, the own denominator, the directed
  intervention (one candidate score changes only its own branch logit/gradient).
* Q3 downstream: the #277 evaluator, the 2018 population (24,772 rows), the same-checkpoint SIDs:
  triangle vs co-occurrence ΔP with the paired CI lower bound > 0, N/C not risen; each branch arm vs
  the native baseline reported under the same rule.
