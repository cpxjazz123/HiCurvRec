## #310 — result: the recall gap is a SID-generation phenomenon concentrated at step 1 (and persists after it)

**Replay verification**: both checkpoints replayed read-only (beam 20, infer batch 512, bf16) with
tracing; per-sample target_rank mismatches **0 / 24,772** for both models; replay R@10 == published
(0.103585 / 0.078274). Checkpoints `8ce4f64f…` / `3a0ca293…`, SIDs `a4aae887…` / `ab949411…`.

**Earliest loss stage** (share of samples):

| stage | behdcb (H) | brLH (L) |
|---|---|---|
| step 1: true L1 out of beam | 48.91 % | 57.54 % |
| step 2: L2 out | 33.72 % | 29.45 % |
| step 3: L3 out | 4.02 % | 3.12 % |
| final merge: squeezed from final 20 | 0.88 % | 0.44 % |
| survived (true SID in final 20) | 12.47 % | 9.45 % |

L1 vocab-rank median: 18 (H) vs 29 (L). Log-gap decomposition of the survival difference: **step 1
67 %, step 2 37 %**, step 3 4 %, final merge −8 % (L slightly better).

**Item level**: hit | SID in final 20 = 83.1 % / 82.8 %; hit | SID absent = 0 both; fallback hits
= 0 both → the 2.531 pp gap is ~99 % SID generation, ~1 % item ranking. Duplicate SIDs (365 codes /
460 items H; 339 / 429 L) cap the ceiling equally.

**#309 classes**: the step-1 deficit repeats in every class — largest where the same relation is
demanded under both SIDs (both-shared: 9.2 % vs 18.1 %); in the low-only class step 1 is similar
and the difference moves to step 2.

**Forced-true-L1 diagnostic** (not counted in R@10): given the true L1, hit = 49.24 % vs 45.68 % —
gap +3.56 pp, *larger* than the natural 2.53 pp; L gains proportionally more (5.84× vs 4.75×), but
later steps still differ. So the gap is not exhausted by the first token; both step 1 (its own L1
choices) and later steps contribute, and curvature cannot be credited from these observations.

Evidence: `results/research/issue310/{REPLAY_310.json,ANALYSIS_310.json,VERDICT.md}`,
`replay_310.py`, `analysis_310.py`, `TRACE_*.npz` (regenerable).
