# Issue #344 — DIAGNOSIS

## Phenomena

- #343: the candidate (0.097610) is below the frozen baseline (0.103585); its true L1 in beam 0.6901
  vs the baseline 0.5109, but its conditional L2 given L1 is 0.226 vs 0.340 — the coarse-code
  survival improvement did not reach the recall and cannot be attributed to the behavior weight alone.
- #340/#341: the loss-side hard-negative levers were misallocated; #342: the geometry auxiliary was
  too weak.

## Competing explanations for the #343 shortfall

| id | explanation | evidence | status |
|---|---|---|---|
| H1 | The binary contrast discards the **relative weights among multiple observed successors**; the encoder/SID cannot learn the directional next-item distribution, so the conditional L2 (the first ambiguous level) collapses. | #343: L1 up, conditional L2 down; the baseline's conditional L2 0.340. | SUPPORTED (partial) |
| H2 | The coarser L1 retention is orthogonal to the recall; only the L2/L3 conditional ranking matters and needs a better target, not more contrast strength. | #343's stepwise; #341's competitor analysis. | UNTESTED |
| H3 | The pipeline variance bounds sub-0.006 differences; any mechanism's effect is invisible. | #342/#343's cross-regime differences (~0.002). | SUPPORTED (partial) |

## The six pre-dispatch questions

1. **Problem**: whether preserving the directed next-item distribution (soft successors) improves the
   quantized relative ordering and the final recall over the frozen baseline.
2. **Evidence**: #343's conditional-L2 collapse with a binary contrast; the observed successors' relative
   weights are unused by the current loss.
3. **Mechanism**: a soft CE over the smoothed directed counts with independent source/target
   projections on the quantized residual proxy injects the directional distribution into the encoder
   and codebooks; the head is training-only, the inference unchanged.
4. **Substantive difference**: a different supervision target (a distribution over successors, not a
   one-hot contrast), with asymmetric logits and a candidate denominator that keeps the unobserved
   items as smooth negatives (not asserted negatives).
5. **Judgement metric**: the candidate vs the frozen baseline's user-paired test Recall@10 with the
   pre-registered 95 % CI lower bound > 0; the stepwise reconciliation; the held-out event-level
   transition ranking/NLL.
6. **Knowledge if it fails**: whether the directional successor distribution is a relevant lever at
   this stage (the whole soft-target replacement vs the baseline), and the quantized representation's
   event-level transfer quality.

## Constraints

- One candidate, one seed, 2018 only; the baseline reused; the attribution among soft labels, the
  directional head and the gradient routing is not separable (the issue states this).
