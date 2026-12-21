# Round 156 diagnosis: G8 item-shared global view weights

## Evidence from Round 155
- G7 combined global full-pair JSD Pearson correlation with log(N-1)-normalized local top-10 neighbor contrastive loss and scored R@10 `0.100153`, the best adaptive variant: `+0.2180 pp` over G3, `-0.0969 pp` below G_uniform `0.101122`.
- G7 recovered target geometry (effective rank `27.2971` vs uniform `27.3148`, valid Pearson `0.416073` vs uniform `0.413085`) and achieved the best SID L1 Hard ER (`0.784071` vs uniform `0.796989`), but still had more distinct L1 codes (`59` vs `52`) and lower conditional G3 (`1.6972` vs `1.7584`).
- Per-item attention scorers can assign different view weights to each item, potentially fragmenting coarse SID clusters even when global/local target metrics improve.

## Hypothesis for Round 156 (G8)
Replace per-item attention scorers with **item-shared global view weights**: 3 scalar logits initialized to zero (= uniform 1/3 on fully available items), masked softmax over available views, shared across all items; projections frozen from exact G_uniform replay; trained with the same G7 objective `L_global_pearson + L_local_contrastive / log(N-1)`.
With only 3 scalar parameters, the fusion can adjust global view balance without per-item target fragmentation, preserving coarse SID sharing and retaining G7 relation gains.

## One-variable change vs G7
- Keep exact G_uniform replay initialization (`max_abs_diff=0`), frozen projections, all other immutable conditions, native dynamic vocab, determinism, and the identical G7 global+normalized-local objective.
- Replace the per-item scorer MLPs with one shared 3-logit global attention vector applied uniformly to every item (respecting per-item view availability masks).

## Falsifiable prediction
G8 should preserve target effective rank/Pearson while reducing L1 fragmentation (distinct L1 toward 52 and conditional G3 toward 1.758) and improving or matching G7 R@10 `0.100153`, ideally closing the `-0.0969 pp` gap to G_uniform `0.101122`. If G8 does not improve, even global shared view weighting is insufficient under the current supervision/quantization alignments.
