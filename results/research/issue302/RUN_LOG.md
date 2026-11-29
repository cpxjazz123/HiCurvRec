# Issue #302 — RUN_LOG

## Freeze (2026-11-29)

* issue: #302 `Stage2: use conditional sectional curvature to select missed positive pairs for auxiliary training`
* body: `results/research/issue302/ISSUE_BODY.md`, sha `7c5a31abc394076d`
* INFRA_MODE = `FROZEN`; the current framework; the 2018 dataset; Stage2 only; Stage3 forbidden.
* Arms: the two branch variants over the **missed-positive pool** — M1 the co-occurrence order
  (control) and M2 the curvature order (the test). Both reuse the #300 branch structure; the frozen
  B (the #300 co-occurrence run, SID `5d232671…`) is used only to build the pool and as the
  historical reference.

## Pre-registered rules (frozen before the runs)

* Pool: the training graph's known positive edges whose two endpoints' L1 prefixes differ under the
  frozen B SID (the B model did not keep them together). Per anchor, the missed-positive targets.
* M1 order: the co-occurrence count (desc), then the degree/CN closeness.
* M2 order: within the same anchor and the matched co-occurrence/degree/CN stratum, the conditional
  BFS curvature percentile (HIGHER = more likely a true associate; the #290/#291 study), then the
  same tie-breaks.
* Budget: K = 4 extra positives per covered anchor; the extra negatives shared item by item across
  the arms; the branch coefficient, the init, the seed and the data order frozen (the #300 values).
* Diagnostics only (not admission): the late-window reappearance rate.

## Acceptance (frozen)

* S1 the tables' integrity (the pool sizes, K, the shared negatives) and the off switch.
* S2 the branch's real path: shapes/legality, the directional sampling check, the encoder-only
  gradient.
* S3 downstream: P vs M1 with the paired CI lower bound > 0; N/C not risen (#277, the 2018
  population). Plus the repair rate on the frozen B missed-retention subset (the training edges vs
  the independent validation edges reported separately).

## Results

* M1 (cooc): P 0.154327 / N 0.007420 / C 0.050191; M2 (curvature): 0.152793 / 0.007170 / 0.054626.
* M2 vs M1: dP −0.001534 [−0.004481, +0.001574]; dN −0.000250 [−0.000296, −0.000206]; dC +0.004435.
* The missed-retention repair rate (frozen B): M1 2.955 % train / 2.716 % validation; M2 3.316 % /
  3.170 % — the first measurable positive curvature effect (edge level, incl. independent
  validation edges), but the SID-level P/C criteria fail.
