
## 2026-12-02 identity correction (#449)

The E11/E12 formal SIDs (`0625df11…`, `41f72c23…`) were produced while the
candidate source still resolved `results/research/issue378/graph_coords.npz`
and `train_rqvae.py` called `GraphTarget()` without the curvature target. Their
metrics therefore record the old target (`a386926a…`, content
`3b77e7b0…`), not the positive-suppression/pruning targets. The scores remain as
source-limited diagnostics; they are **not** evidence that the named curvature
intervention was active. See `IDENTITY_INVALID.json`. The candidate source now
declares target path/SHA/content digest/rule ID and rejects the old target.

## E11 positive-curvature suppression (2026-12-02) FAILED — target identity invalid (#449)
- rule: `w * exp(-relu(kappa_e))`
- target coverage 0.999093, Stage2 SID 0625df11..., collision 0.03850, L1 margin mean 0.06722
- Stage3 Dec-02-2026_11-35-11: R@5 0.0790005, R@10 0.0974487 -> below graphcoord 0.1029406 and baseline 0.1031406
- R2 upload blocked: training_metrics.jsonl lacks final `train_end` (new Stage3 writer behavior); upload_stage3.py refuses. Not an SID binding issue.
- reproducibility: results/stage2_RQ-VAE/_runs/stage2_37c645aaa6c744de9249d7a444dc337e/TIGER_2018_graphpos_rq/result; Stage3 tree above.

## E12 curvature-quartile pruning (2026-12-02) FAILED — target identity invalid (#449)
- rule: keep edges with `kappa_e < q75`, weights 1 (removes the most positively curved quartile)
- target coverage 0.995364, Stage2 SID 41f72c23..., collision 0.03830, L1 margin mean 0.06336
- Stage3 Dec-02-2026_11-51-03: R@5 0.0799693, R@10 0.1009204 -> below graphcoord 0.1029406 and baseline 0.1031406
- R2 upload not attempted yet; same Stage3 `train_end` writer gap as E11.
- reproducibility: results/stage2_RQ-VAE/_runs/stage2_4b434678bd164c39bfbfa671cfd35b24/TIGER_2018_graphprune_rq/result

## Source-limited scores (mechanism activation invalid)
| direction | graph operation | R@10 | delta vs graphcoord |
|---|---|---|---|
| E11 positive suppression | downweight kappa>0 edges | 0.0974487 | -0.0054919 |
| E12 quartile pruning | remove kappa>=q75 edges | 0.1009204 | -0.0020202 |
| E10 graphclin | w*(1+0.1*kappa) | 0.1029406 | (reference) |
| base_rq | unweighted | 0.1031406 | +0.0002000 |

Because E11/E12 consumed the old `issue378` target, neither their scores nor any delta against E10 is attributable to the named curvature interventions. The table is retained only as source-limited diagnostics. The earlier sentence attributing the E10 difference to smooth linear upweighting is withdrawn; it was not established by these runs. No next direction is selected from these invalid scores.

## E13 curvature-selective 2-hop diffusion (2026-12-02) FAILED
- rule: first order unchanged; second order only through edges with `kappa < median(kappa) = -0.1875` (38.2% of listed edges)
- target coverage 0.999093, Stage2 SID a65c0d43..., collision 0.036384, L1 margin mean 0.064029
- Stage3 Dec-02-2026_12-18-39: R@5 0.0802115, R@10 0.0989020 -> below graphcoord 0.1029406 and base_rq 0.1031406
- in-test trace shards + manifest written; after #454 namespace fix the merge produced `decode_trace.npz` with `rank_mismatches=0` and R2 archive 191
- reproducibility: results/stage2_RQ-VAE/_runs/stage2_4532b8af09cc444ebfe3c5006f710c0d/TIGER_2018_graphlow2_rq/result
