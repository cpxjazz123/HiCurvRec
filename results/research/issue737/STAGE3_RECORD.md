# Issue #737 — Rotation Trick Stage3 record

- Stage2 SID: `results/stage2_RQ-VAE/_runs/stage2_e2efdce3ff5b4ba0b03e5bfaa7ba7d4b/TIGER_2018_rot2_rq/result/item_sids.json`
- SID SHA-256: `11f3560f6f3b9a4fb408efc382b0860e6bb7131c6c4da1e1a4a90ef5ea94f226`
- Stage2 run: `stage2_e2efdce3ff5b4ba0b03e5bfaa7ba7d4b`
- Stage3 snapshot: `9956a50d6d8dc8f9af4ec979250c6e892f02f33e`
- trainer SHA-256: `a0780aa6892b694538de2265172e0691fe48cb425c2f2757d4d21c1b1f9ecd96`
- beam SHA-256: `22632b0cf42d4cd4c43ca089ab4b5a77e5472aaf00c308d4e87c8449106a8df6`
- generation: `Dec-06-2026_16-35-49`
- layout: single GPU (`world_size=1`), train batch 4096, infer batch 512
- protocol: 150 epochs, seed 42, beam 20, `NO_EVAL=True`, `SKIP_TEST=False`
- collision waiver: `true` (three-code collision `0.4226970` ≥ 0.40)

## Result
| metric | value |
|---|---:|
| n_eval | 24,772 |
| Recall@10 | **1,877** (0.07577103181010819) |
| Recall@5 | 1,602 (0.0646697884708542) |
| NDCG@10 | 0.05991612730771582 |
| NDCG@5 | 0.056345692456691965 |
| completed epochs | 150 |
| Stage3 checkpoint | `…/ckpt/Amazon_2018_Instruments/Dec-06-2026_16-35-49/HG_Rec_best.pth` |
| checkpoint SHA-256 | `94bb506ae95d90b239e7d0432aae9ba19b6f0b42e07adcb817de7f3487d0812c` |

## Artifact note
The frozen Stage3 snapshot `9956a50d` predates in-test `decode_trace.npz` / `decode_trace_table.csv`; this run produced `predictions/` and `test_final.json` only. No replay/backfill was performed (same-run beam constraint).
