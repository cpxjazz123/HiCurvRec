## #315 — result: the aux accuracy is the L1 prior; the Stage3 decoder does use history

**A (aux heads, held-out, true L1 given)**: the published Top-1 is reproduced exactly (0.23102697,
auxS). The within-stratum permuted history changes 12.5 % of the individual Top-1 predictions but
not the accuracy (+0.000081, CI [−0.00032, +0.00048]); the training-set P(L2|L1) majority baseline
is **higher: 0.235710** (head − prior = −0.00468). The two heads (stop-grad vs gradient) are
identical.

**B (Stage3, same population, own-SID strata, replays 0 mismatches)**:

| model | real R@10 | perm R@10 | real L2\|L1 | perm L2\|L1 | Δ paired [95 % CI] |
|---|---|---|---|---|---|
| beh/dcb | 0.103585 | 0.064508 | 0.3399 | 0.3015 | **+0.02317** [+0.0148, +0.0316] |
| brLH | 0.078274 | 0.040974 | 0.3064 | 0.2536 | **+0.03652** [+0.0256, +0.0476] |

The real history carries a real conditional-L2 signal in the Stage3 decoder; the L1 survival is
bit-identical under the permutation for both models (step 1 invariant to the within-length-stratum
swap). So: the auxiliary head's 0.2310 = the L1 prior (objective failure, not a data property),
while the downstream decoding genuinely uses history.

**Falsifiable next mechanism**: remove the L1-prior shortcut (predict the L2 residual above the
L1-conditional prior, or re-weight/balance against the frequency prior) with the #314 stop-gradient
kept. Prediction: the held-out conditional L2 Top-1 exceeds the 0.235710 prior baseline and the
real-vs-permuted difference turns positive; the SID stays healthy (C ≈ 0.04). The permutation
numbers are separate diagnostics, not downstream evidence for #314.
Evidence: `results/research/issue315/{ANALYSIS_315A.json,ANALYSIS_315B.json,analysis_315a.py,analysis_315b.py}`.
