# Issue #1136 contract — offline relative ORC prior screening

- Scope: offline diagnostic only. Input is `results/stage0_build_parquet_2018/train.parquet`; the test set is never read.
- Temporal split per user, preserving order: first 50% early graph, next 25% calibration (recorded only), last 25% independent validation.
- Curvature is computed only from the early graph. Validation labels never enter graph construction or curvature.
- Five registered motif graphs: m3, wedge, m4, ffl (directed, not symmetrised), recip.
- ORC: lazy uniform neighbour measure, `alpha=0.5`; unweighted shortest-path ground metric; exact `W1`; `kappa=1-W1/d`.
- Relative score: `w * exp(clip(kappa - row mean, -3, 3))`; row centering is monotone and cannot change edge ranking.
- Comparable pairs: same source, early weights within 25%, one validation-positive and one validation-negative neighbour; behavioural ties excluded.
- Support floor: at least 20 sources and 100 pairs.
- Positive rule: `ORC - max(raw, shuffle q95) >= 0.02` and source-bootstrap 95% CI lower bound > 0.5.
- Runtime controls (v5, before m4/ffl/recip results): at most 30 degree-eligible sources, degree <= 48, at most 50 pairs per source; deterministic label-free hashes.
- No Stage2/SID/Stage3/Stage4/R2, no replay, no test-set tuning, no model or production-graph change.
