# Issue #1004 Phase 2: unified K_geo v23 vs Phase 1 Euclidean baselines

Single card, latest deterministic framework, one full Stage2 -> SID -> Stage3 chain per motif. No Stage4/R2, no replay, no multi-seed (issue update).

## Results

| motif | arm | hits | R@10 | R@5 | NDCG@10 | NDCG@5 | SID sha256 | gate | Phase 1 hits | S_single | delta | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wedge | TIGER_2018_graphwedge_geokernel_v22_rq | 2028 | 0.0818666 | 0.0687066 | 0.0641428 | 0.0599450 | 7aaf8db8… | passed | 1981 | 2011 | +47 | positive |
| m4 | TIGER_2018_graphm4_geokernel_v20_rq | 2096 | 0.0846117 | 0.0702810 | 0.0653680 | 0.0607699 | 37e87365… | passed | 2021 | 2051 | +75 | positive |
| m3 | TIGER_2018_graphm3_geokernel_v23_rq | 1766 | 0.0712902 | 0.0592605 | 0.0553549 | 0.0514618 | b3e0b8e4… | passed | 1778 | 1808 | -12 | negative |
| recip_k64 | TIGER_2018_graphrecip_geokernel_v23_rq | 1785 | 0.0720572 | 0.0604311 | 0.0562730 | 0.0525321 | 1980f953… | passed | 2136 | 2166 | -351 | negative |
| ffl | TIGER_2018_graphffl_geokernel_v23_rq | 1646 | 0.0664460 | 0.0555466 | 0.0517804 | 0.0482970 | a1d84a8f… | passed | 1769 | 1799 | -123 | negative |

`n_eval = 24,772`; `hits = round(R@10 x n_eval)`; `S_single = Phase 1 hits + 30`.

## Guards (SID)

| motif | L1 coll | L2 coll | L3 coll | L1 unique | target coverage |
|---|---|---|---|---|---|
| wedge | 0.9746 | 0.3678 | 0.0439 | 252 | 0.9990929248135456 |
| m4 | 0.9750 | 0.3523 | 0.0391 | 248 | 0.9830679298528523 |
| m3 | 0.9763 | 0.4372 | 0.0739 | 235 | 0.7913727071155009 |
| recip_k64 | 0.9759 | 0.3932 | 0.0520 | 239 | 0.20681314251159041 |
| ffl | 0.9743 | 0.2815 | 0.0273 | 255 | 0.6937109453739165 |

`l1_hard_er` is null (script removed); P/N/C not applicable (K_geo is the mechanism, no curvature sign split is recorded here).

## Target lineage disclosure

The Phase 2 v23 arms use their own coordinate targets; none is byte-identical to the Phase 1 target:

| motif | Phase 1 target | Phase 2 target | same digest |
|---|---|---|---|
| wedge | /fs04/ar57/wenyu/GeneRec/results/research/issue501/motif_wedge_coords.npz (`4f60717c6178`) | /fs04/ar57/wenyu/GeneRec/results/research/issue834/graphwedge_geokernel_v22_coords.npz (`6a83c86ae7e9`) | False |
| m4 | /fs04/ar57/wenyu/GeneRec/results/research/issue495/motif_sq_coords.npz (`b361d9405046`) | /fs04/ar57/wenyu/GeneRec/results/research/issue827/graphm4_geokernel_v20_coords.npz (`39d1f2c1da00`) | False |
| m3 | /fs04/ar57/wenyu/GeneRec/results/research/issue488/motif_tri_coords.npz (`48869ef82849`) | /fs04/ar57/wenyu/GeneRec/results/research/issue839/graphm3_geokernel_v23_coords.npz (`48e437346e0a`) | False |
| recip_k64 | /fs04/ar57/wenyu/GeneRec/results/research/issue956/graphrecip_k64_base_coords.npz (`49c1d01c69f3`) | /fs04/ar57/wenyu/GeneRec/results/research/issue843/graphrecip_geokernel_v23_coords.npz (`a55c0c1a6314`) | False |
| ffl | /fs04/ar57/wenyu/GeneRec/results/research/issue498/motif_ffl_coords.npz (`930bd7477e97`) | /fs04/ar57/wenyu/GeneRec/results/research/issue846/graphffl_geokernel_v23_coords.npz (`6ce3feee7451`) | False |

This means the paired hit differences mix mechanism and target-generation differences; the verdicts above are reported against the issue's `S_single` rule but are not a pure same-target ablation. For recip and ffl the lineage difference is largest (k64 base vs v23 recip; undirected vs directed ffl).

## Adapter / incidents

- All five v23 trainers received only global-4096 gradient accumulation plumbing; `model/*.py` untouched, 3 accumulation tests pass per arm (`ADAPTER_DIFF.json`).
- Stage2 admission for ffl first failed because the Stage2 warm daemon had cached another tree's `train_rqvae`; clearing the daemon fixed it.
- Stage3 for ffl first failed in the warm daemon fork (`Cannot re-initialize CUDA in forked subprocess`). The #1014 fix (`GENREC_WARM_DAEMON=1`, sitecustomize skips CUDA probing) required reloading the stage3 MCP server; after that the run completed.
- The runner records one full chain per motif; failed attempts before the fixes are not counted.

## Verdicts

- wedge: **positive** (2,028 >= S_single 2,011; +47 vs baseline).
- m4: **positive** (2,096 >= 2,051; +75).
- m3: **negative** (1,766 < baseline 1,778; -12).
- recip_k64: **negative** (1,785 vs 2,136; -351, target lineage differs).
- ffl: **negative** (1,646 vs 1,769; -123, target lineage differs).

Evidence: `PHASE2_RESULTS.json`, `PHASE2_RAW.json`, `ADAPTER_DIFF.json`, `CAMPAIGN.log`.
