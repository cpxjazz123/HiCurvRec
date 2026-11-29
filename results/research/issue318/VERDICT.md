# Issue #318 — VERDICT

## Part A — the auxiliary head's history input (auxC2, #317's arm)

* The auxiliary input is the encoder output of **the single last-history item (the anchor)** —
  the pair definition reads `history[-1]` only; no earlier position enters the tensor. The
  "full matched permutation" and the "anchor swap" are therefore the **same** operation for this
  path.
* Anchor swap (21,881 rows changed): Top-1 0.236154 → 0.236194, MRR 0.371608 → 0.371708, paired
  MRR difference −0.000100 [−0.000352, +0.000140]. Classes: 92.81 % vector changed / ranking
  unchanged; 7.19 % ranking changed; 0 % "not read" only in the sense that the earlier positions
  never reach the tensor (they are outside the input by construction).

## Part B — the Stage3 decoder's history positions (dcb, LH; replays 0 mismatches from #310/#315)

| model / pass | L1 survived | L2\|L1 | R@10 | L2 rank median |
|---|---|---|---|---|
| dcb real | 0.5109 | 0.3399 | 0.103585 | 5 |
| dcb last-item swap | 0.5109 | 0.3015 | 0.064712 | 6 |
| dcb first-item swap | 0.5109 | 0.3015 | 0.064512 | 6 |
| LH real | 0.4246 | 0.3064 | 0.078274 | 6 |
| LH last-item swap | 0.4246 | 0.2508 | 0.038309 | 8 |
| LH first-item swap | 0.4246 | 0.2506 | 0.038229 | 8 |

Paired L2-survival losses (user bootstrap): dcb last +0.02327 [0.01501, 0.03183], first +0.02317
[0.01495, 0.03172]; LH last +0.03878 [0.02765, 0.04952], first +0.03900 [0.02793, 0.04978].

**The decoder reads every history position, and corrupting any single position (first or last)
costs about as much as the whole matched permutation (#315: +0.0232 / +0.0365)** — the history
signal is distributed, not concentrated at the last item. The L1 decode is again bit-invariant to
all interventions.

## Conclusion and the single follow-up hypothesis

* The aux path's input is structurally minimal (one anchor item); the decoder's input covers the
  full history, and each position carries comparable signal. The aux-level nulls (#315–#317) are
  therefore explained by the **input definition**, not by the data or the labels.
* **Follow-up hypothesis (falsifiable)**: widen the auxiliary input to a pooled representation of
  the full history (e.g., the mean/last-k encoder outputs of the history items) with the
  stop-gradient kept. Prediction: the held-out real-vs-permuted conditional-L2 MRR gain turns
  positive (CI above 0) and the conditional L2 survival improves, while the SID stays healthy
  (C ≈ 0.04). Control: the same objective with the single-anchor input (this arm) reproduces the
  null.
* Evidence limits: the single-position swaps are diagnostic only (not in R@10); the aux path's
  "earlier positions unread" is structural (verified from the input construction and the
  bit-identical representation); the Stage3 #318 numbers are observational.

Artifacts: `ANALYSIS_318A.json`, `ANALYSIS_318B.json`, `analysis_318a.py`, `analysis_318b.py`.
