# Issue #1136 diagnosis

## Observations

1. Early graph coverage is broad (e.g. m4 7,441 valid nodes / 188,142 edges), but behavioural pairs are sparse after requiring one positive and one negative neighbour with matched raw weight.
2. The structural ORC signal is nearly flat: sampled ORC standard deviations are 0.092–0.439, and only 1.62–4.00% of items have at least two computed incident values with non-zero range.
3. Raw edge weight is often uninformative or empty: m4 has 2 non-tied raw pairs; recip has none. This makes the raw contrast unreliable in exactly the sparse motifs.
4. `ffl` cannot meet the support floor under directed transport (9 sources, 36 pairs); symmetrising it would change the registered direction and was not done.
5. ORC improvements over raw exist descriptively (wedge +0.073, m3 +0.076, m4 +0.455 from a 2-pair raw base), but none clears the same-source shuffle q95 by 0.02; m3/m4/recip ORC is below shuffle q95.

## Competing explanations

- **H1 (relative ORC is a useful prior):** rejected; no motif passes.
- **H2 (sparsity makes all contrasts underpowered):** partially supported; m4 raw and recip raw are too sparse, but wedge has 116 pairs and still fails.
- **H3 (early graph topology insufficient):** supported descriptively by the 1.6–4.0% resolvable fraction; the screen cannot distinguish "flat curvature" from "insufficient behavioural contrast".
- **H4 (runtime caps caused the negative):** not supported as the sole cause, but the caps matter: the uncapped-degree v2 wedge run was **WORTH_PILOT** (0.8556 vs 0.6619) on 482 sources, while the degree-capped v3/v4/final runs are **NO_EVIDENCE**. The v2 wedge advantage is therefore attributable to high-degree sources and is retained only as a sensitivity warning, not a positive result. m3 is negative in v2/v3/v4/final; m4 is negative in v4/final.

## Consequence

Do not launch a relative-ORC Stage2/3 pilot on these five motifs. If this line is revisited, pre-register a **higher-resolution structural diagnostic** (e.g. exact per-source curvature range over all early incident edges) before another training authorisation.
