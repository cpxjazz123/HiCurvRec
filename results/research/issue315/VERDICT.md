# Issue #315 — VERDICT

## Part A — the auxiliary head vs the L1 prior and the permuted history

Held-out valid pairs, true L1 given, legal boundary fixed; the donor permutation within
(target L1 × history length) strata (2891 strata, 21,881 rows changed, seed 42). The published
Top-1 is reproduced (0.23102697 exactly, auxS).

| measure | auxS (stop-grad) | auxC (gradient) | frequency prior |
|---|---|---|---|
| real history Top-1 | 0.231027 (Top-3 0.3936, Top-10 0.6251) | 0.231027 | — |
| permuted history Top-1 | 0.230946 | 0.230946 | — |
| difference (real − perm) | **+0.000081** (CI [−0.00032, +0.00048]) | +0.000081 | — |
| Top-1 prediction changed by permutation | 12.51 % | 12.51 % | — |
| **training P(L2 \| L1) majority baseline** | **0.235710** (Top-3 0.4120, Top-10 0.6628) | — | **0.235710** |
| head − frequency | **−0.004683** | −0.004683 | — |

**The auxiliary head's accuracy is fully explained by the L1 label prior**: the training-set
P(L2|L1) majority baseline is *higher* (0.2357 vs 0.2310), the permuted history changes 12.5 % of
the individual predictions but not the accuracy, and both heads are identical.

## Part B — the Stage3 conditional L2 retention, real vs permuted history

Same test population, true L1, original legal boundary, own-SID strata (target L1 × history
length), the real replay reproduces the archive exactly (0 mismatches for both models):

| model | real R@10 | perm R@10 | real L2\|L1 | perm L2\|L1 | Δ (paired) | 95 % CI |
|---|---|---|---|---|---|---|
| behold dcb | 0.103585 | 0.064508 | 0.3399 | 0.3015 | **+0.02317** | [+0.01479, +0.03163] |
| brLH | 0.078274 | 0.040974 | 0.3064 | 0.2536 | **+0.03652** | [+0.02561, +0.04764] |

* The **real history carries a real conditional-L2 signal** in the Stage3 decoder (+2.3 pp / +3.65 pp
  L2 survival given the true L1; R@10 nearly halves under the matched permutation) — unlike the
  auxiliary head, the downstream decoder does use the history.
* The L1 survival is **identical** under the permutation (dcb 0.510859, LH 0.424633, bit-equal):
  in these models the first-token decision is invariant to the within-length-stratum history swap —
  consistent with #310's finding that step 1 is not the differentiator.

## Conclusions

1. The #314 heads' 0.2310 accuracy **cannot be read as a history signal**; it is the L1 prior
   (the head is even 0.5 pp below the majority baseline). The high accuracy is not evidence that
   the auxiliary task learned the history.
2. In the real Stage3 decoding the history matters (paired gains above 0), so the failure of the
   auxiliary head is an *objective* failure (the L1 condition lets the head short-circuit), not a
   property of the data.
3. Falsifiable next mechanism: **remove the L1-prior shortcut** from the auxiliary objective —
   predict the L2 *residual above the L1-conditional prior* (or re-weight the loss against the
   frequency prior / balance within-L1 candidate frequencies), with the encoder stop-gradient kept
   (the #314 collapse stays off). Prediction: the held-out conditional L2 Top-1 exceeds the
   0.235710 prior baseline and the real-vs-permuted difference becomes positive; the SID stays
   healthy (C ≈ 0.04). This is a proposal only — the #315 permutation numbers are not downstream
   evidence for #314.

## Limits

One dataset, one seed, two models in Part B; no Stage3 for the #314 SIDs (#314's SID R@10
untested); the L1-invariance observation is aggregate (per-row differences exist).

Artifacts: `ANALYSIS_315A.json`, `ANALYSIS_315B.json`, `analysis_315a.py`, `analysis_315b.py`.
