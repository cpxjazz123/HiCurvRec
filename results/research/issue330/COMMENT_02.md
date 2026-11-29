## #330 — result: the co-occurrence-weighted distances significantly improve the curvature-guided sampling

One change on the frozen #304 protocol (strata/pool/budget/negatives/loss/config): the curvature
signal's distances are the weighted shortest paths (edge length `1/(1+log1p(cooc))`,
median-scaled), replacing the BFS hops. Pre-training: the equal-edge restoration is exact
(98.3M pairs, diff 0.0); 925/39,540 slots (2.3 %) change vs S2.

Stage3 (frozen protocol, n = 24,772): **brW 0.089496**, S2 0.077749, S1 0.075610. Paired
bootstrap: **vs S2 +0.011747 [+0.008679,+0.014736]**, **vs S1 +0.013887 [+0.010898,+0.016955]**,
Holm p=0 both — both confirmatory comparisons PASS (the 95 % CI lower bounds > 0).

Layers: L1-in-beam 0.2471 vs 0.2174 (+2.97 pp), L2|L1 0.4397 vs 0.4321, L3|L2 0.8377 vs 0.8436,
full SID 0.0910 vs 0.0792; mean L1 rank unchanged (2.079 vs 2.083). The gain is the correct L1
entering the beam.

Stage2 P/N/C: 0.151784/0.006882/0.045958 vs S2 0.156104/0.007397/0.045757 — the Stage2 metrics do
not predict the Stage3 gain (as the issue cautioned). R2 archive: `r2:genrec/124/` (40 files,
decode trace rank_mismatches 0). Evidence: `results/research/issue330/`.
