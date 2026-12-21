# Round 155 diagnosis: G7 global correlation plus normalized local neighbor supervision

## Evidence from Round 154
- G6 pure local top-10 neighbor contrastive loss trained from exact uniform initialization on frozen projections and scored R@10 `0.096964` vs G3 `0.097974` and G_uniform `0.101122`.
- Pure local loss collapsed target geometry: effective rank `27.3148 -> 8.5281`, valid JSD Pearson `0.4131 -> 0.2505`, valid top-10 overlap `0.0569 -> 0.0404`; attention concentrated on C4 (`0.7457`); SID L1 distinct `52 -> 109`, L1 Hard ER `0.796989 -> 0.875464`.
- Stage5 validation target top-10 hits stayed positive (`+1.8840 pp`, p=`4.69e-38`), showing target metrics remain decoupled from downstream SID/T5.
- G3 global correlation kept target geometry healthy but weakly drifted local neighbors and still scored `0.097974`.

## Hypothesis for Round 155 (G7)
Combine the G3 global full-pair JSD Pearson correlation loss with the G6 local top-10 neighbor contrastive loss at fixed normalized equal weight:
`L_G7 = L_global_pearson + L_local_contrastive / log(N - 1)`,
where `N=3087` train-support items, local positives are deterministic row top-10 JSD neighbors (k=10 fixed, temperature 1.0, self excluded), and the normalizer `log(N-1)` is fixed (no tuning). The global term should prevent target geometry collapse while the local term preserves top-10 neighborhood membership, improving coarse SID sharing and test R@10 relative to G3/G6.

## One-variable change vs G3/G6
- Keep exact G_uniform initialization, frozen projections, attention-only training, all other immutable conditions, native dynamic vocab, and determinism.
- Phase 1 remains exact G_uniform replay.
- Phase 2 uses G3 global Pearson plus G6 local top-10 neighbor contrastive loss normalized by `log(N-1)` with fixed equal weight 1.0.

## Falsifiable prediction
G7 should restore target effective rank and valid Pearson near G3 while retaining improved top-10 neighbor overlap; SID L1 Hard ER should recover toward G_uniform, and test R@10 should exceed G3 (`0.097974`) and approach/exceed G_uniform (`0.101122`). If G7 still falls below uniform, combining these objectives on frozen uniform projections is insufficient.
