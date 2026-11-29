# Issue #310 — VERDICT

## Replay verification

Both checkpoints replayed read-only with the archived eval configuration (24,772 test rows,
beam 20, SFT single-card infer batch 512, bf16 autocast) reconstruct the archive **exactly**:
per-sample `target_rank` mismatches = **0 / 24,772** for both models (tracing included); replay
R@10 = published (behdcb 0.103585, brLH 0.078274). Identities: SIDs `a4aae887…` / `ab949411…`
checked against the Stage3 record; the HG_Rec checkpoints `8ce4f64f…` / `3a0ca293…`.

## Where the true prefix is lost (earliest stage)

| stage | behdcb (H) | brLH (L) |
|---|---|---|
| step 1 — the true L1 drops out of the beam | 48.91 % | 57.54 % |
| step 2 — L2 drops out | 33.72 % | 29.45 % |
| step 3 — L3 drops out | 4.02 % | 3.12 % |
| final merge — digits survived but squeezed out of the final 20 | 0.88 % | 0.44 % |
| survived all — true SID among the final 20 beams | 12.47 % | 9.45 % |

True L1 vocab-rank quantiles: H p25/p50/p75 = 3/18/57; L = 5/29/84 — L's true L1 is
systematically ranked lower.

Conditional survival: P(step1) H 51.09 % / L 42.46 %; P(step2 | step1) H 33.99 % / L 30.65 %;
P(step3 | step2) 76.8 % / 76.0 %; P(final | step3) 93.5 % / 95.6 %. Log-gap decomposition of the
survival difference (ln 0.1247 − ln 0.0945 = 0.277): **step 1 = 67 %**, step 2 = 37 %, step 3 =
4 %, final merge = −8 % (L slightly better).

## Item-level: the gap is generation, not ranking

* Hit ↔ SID presence is tight: `hit | true SID in final 20` = 83.1 % (H) / 82.8 % (L); `hit |
  true SID absent` = 0 for both; fallback-slot hits = 0 for both. The item-level ranking differs by
  0.3 pp — the R@10 gap (2.531 pp) is ~99 % "the true SID is in the final 20 beams" and ~1 % the
  final item ordering.
* Duplicate SIDs cap the ceiling equally: 365 codes shared by 460 items (H), 339 / 429 (L); items
  that share a code with another are effectively unhittable and produce no fallback hits.

## Stratification by the #309 L1 classes

| class | n | H hit | L hit | H sid-final | L sid-final | H step1 loss | L step1 loss |
|---|---|---|---|---|---|---|---|
| both shared | 2,763 | 0.4238 | 0.3753 | 45.8 % | 40.9 % | 9.2 % | 18.1 % |
| only H shared | 701 | 0.1369 | 0.0870 | 16.7 % | 12.0 % | 18.3 % | 34.1 % |
| only L shared | 768 | 0.1003 | 0.0534 | 13.3 % | 8.1 % | 28.5 % | 30.1 % |
| neither shared | 20,540 | 0.0595 | 0.0389 | 7.8 % | 5.2 % | 56.1 % | 64.7 % |

The step-1 deficit repeats in every class and is largest where the *same* relation is demanded
under both SIDs (both-shared: 9.2 % vs 18.1 %). In the low-only class the step-1 losses are
similar and the difference moves to step 2 (48.1 % vs 53.0 %).

## Forced-true-L1 diagnostic (not part of R@10)

Given the true L1 and free decoding afterwards: hit = 49.24 % (H) vs 45.68 % (L) — gap
**+3.56 pp**, i.e. **larger** than the natural gap (2.53 pp). The first token is not the whole
story: conditioned on the same correct L1, the two models' later steps (L2, L3, final merge) still
differ, and L's natural first-token choices buy back proportionally more (L 7.83 → 45.68 = 5.84×,
H 10.36 → 49.24 = 4.75×).

## Conclusion

* The recall gap is a **SID-generation** phenomenon (≈99 %); the final item ranking is equal.
* The single largest stage is **step 1**: L loses the true L1 out of the beam 8.6 pp more often,
  and its L1 rank distribution is shifted (median 29 vs 18). Step 1 accounts for ~67 % of the
  survival log-gap, step 2 ~37 %.
* The gap does not disappear given the true L1 (it widens to 3.56 pp), so later decoding also
  contributes; the data cannot separate "the SID geometry makes the target's L1 harder to decode"
  from "the decoder's later steps are weaker" — both are present, and neither is attributable to
  curvature from these observations.

## Limits

Observational read-only replay; no retraining, no decoding-rule change. The traces are per-step
summaries (rank, survival) — the full per-step candidate tensors are not archived; the beam-merge
step ("final merge") is the only stage where L is slightly better. Duplicate SIDs cap the
attainable ceiling for both models.
