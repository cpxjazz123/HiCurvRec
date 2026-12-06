# Issue #733 — GRIT-VQ aligned Stage3 record

## Fixed launch identity
- Stage2 SID: `results/stage2_RQ-VAE/_runs/stage2_23ec79cc330d43f0b677117d7e6df49e/TIGER_2018_grit3_rq/result/item_sids.json`
- SID SHA-256: `e707730727e9a177cb7618db5b0e539206214c956b903cd45fca20812249433e`
- Stage2 run: `stage2_23ec79cc330d43f0b677117d7e6df49e`
- Stage3 snapshot: `9956a50d6d8dc8f9af4ec979250c6e892f02f33e`
- trainer SHA-256: `a0780aa6892b694538de2265172e0691fe48cb425c2f2757d4d21c1b1f9ecd96`
- beam module SHA-256: `22632b0cf42d4cd4c43ca089ab4b5a77e5472aaf00c308d4e87c8449106a8df6`
- generation: `Dec-06-2026_15-28-08`
- layout: single GPU (`world_size=1`), train batch 4096, infer batch 512
- protocol: 150 epochs, seed 42, beam 20, `NO_EVAL=True`, `SKIP_TEST=False`
- collision waiver: `true` (Stage2 three-code collision `0.7958073` ≥ 0.40)

## Result
| metric | value |
|---|---:|
| n_eval | 24,772 |
| Recall@10 | **1,982** (0.08000968835782335) |
| Recall@5 | 1,640 (0.06620377845955111) |
| NDCG@10 | 0.061071597407723714 |
| NDCG@5 | 0.05660820100058329 |
| completed epochs | 150 |
| Stage3 checkpoint | `…/ckpt/Amazon_2018_Instruments/Dec-06-2026_15-28-08/HG_Rec_best.pth` |
| checkpoint SHA-256 | `721925539c2fb3956f2f9d30dc8546b745b4a3525dd67c17b357acbf14abb429` |

## Artifact note
The frozen Stage3 snapshot `9956a50d` predates the in-test `decode_trace.npz` / `decode_trace_table.csv` feature. This run therefore produced `predictions/` and `test_final.json` but no in-test decode trace. No replay/backfill was performed, because Issue #733 requires the fixed snapshot and the test beam must come from the same run. This is a protocol limitation of the authorized snapshot, not a missing training result.
