# Issue #345 — DIAGNOSIS

## Phenomena (the #338–#344 lineage)

- #338/#339: the local topology (the closed triangles, the two-hop chains) correlates with the dcb's
  hits, but the new L1 sharing is not the carrier.
- #342: the pre-quantisation geometry auxiliary (the midpoint deviation) did not separate from the
  permuted control; #343: the 75 % behavior weight was below the baseline; #344: the soft transition
  distribution improved the conditional L2 (+10.5 pp on the common sample) but the L1 code collapsed
  (in-beam 0.9999) and the recall fell far below the baseline.
- The common thread: the supervision should act **on the quantised levels that the beam actually
  uses** (L1, L2), not only on the pre-quantisation latent, and it must not shift the codebook usage.

## Competing explanations

| id | explanation | evidence | status |
|---|---|---|---|
| H1 | The quantised L1+L2 levels do not retain the local structural roles beyond what the degree/popularity already imply; directly supervising the roles can add that information. | #342/#344: the latent-side supervision moved the conditional or the coarse code but not the final; the quantised input was never directly supervised. | UNTESTED |
| H2 | Any extra head merely re-weights the codebook usage (the collision), as in #344, and the role signal is noise at this scale. | #344: the soft target collapsed the L1; the risk of the head's gradient routing. | UNTESTED (the cap + the L1+L2-only input aim to isolate it) |
| H3 | The pipeline variance bounds the effect (<0.006); the topological readability may improve without any recall change. | #342/#343's cross-regime differences. | SUPPORTED (partial) |

## Six pre-dispatch questions

1. **Problem**: whether directly supervising the quantised L1+L2 representation to predict the local
   topological roles adds information beyond the degree/popularity and improves the final recall.
2. **Evidence**: the prior supervision targeted the pre-quantisation or the soft targets; the
   quantised levels that the beam uses were never directly taught the structure.
3. **Mechanism**: a small multi-label head on the cumulative L1+L2 quantised vector (the STE path)
   with a capped encoder gradient predicts the pre-registered roles; the codebook update rule and the
   native contrast are unchanged, so the topology signal enters only through the head's gradient.
4. **Substantive difference**: the input is the **quantised prefix actually used by the beam** and the
   objective is a structural multilabel, not a distance/contrast target; the labels are stratified by
   the degree/popularity to avoid the trivial confounds.
5. **Judgement metrics**: the primary vs-baseline user-paired test R@10 (the CI lower bound > 0); the
   held-out per-role AUPRC by stratum; the stepwise reconciliation.
6. **Knowledge if it fails**: whether the local graph roles are learnable from the quantised prefix
   and whether such learnability transfers to the recall at this protocol.

## Constraints

- One candidate, one seed, 2018 only; the baseline reused; no head retraining for the baseline.
- The topology diagnostics cannot substitute the formal recall (the issue states this).
