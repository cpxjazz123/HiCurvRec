# Issue #781 — RQ-OPQ (OneSearch) full Stage2 + Stage3 record

## Verdict

**Experiment completed, no retrain.** Mechanism alignment stays `ALIGNED` (issue
#779, 20/20 behaviours); this issue is the experiment record only. Stage3
`test_R@10 = 0.081301` is below the ten-mechanism reproduction bar
`0.0845`, so this is **not a REPRO_PASS**; per the issue and §19g the measured
run is kept as-is.

## Fixed identity

| Item | Value |
|---|---|
| Authorization HEAD | `a54ea48ed98374ac850b66ef4bf0ebbf4b3ca3e2` |
| Candidate tree | `stage2_RQ-VAE/reproduce/TIGER_2018_rqopq_rq` (implementation `7a0d90897180`) |
| Config SHA-256 | `b401e967386cdd1768c927137e0018fe2870121d8f87454c2327b49533b3de5a` |
| Stage2 run | `stage2_0d911a1988e04b3c821864cd552111bf` |
| Stage2 source digest | `ae5e0509cb723862ab6692444268fa5c8393adaa67c5fc71d992c936b353b978` |
| Stage2 world / batch | 4 ranks × 4096 per rank, 1000 epochs, seed 42 |
| SID | `item_sids.json`, 9,922 items, SHA-256 `1af7957df8969192c6136f99f48d621e2d8dda16282e7df2ad57e824b10356d7` |
| Stage2 checkpoint | `rqvae_best.pth`, SHA-256 `7af7abb0170cc365b96d1c6eda64d4058b045f4e4f791acf7b97fad90bdb4178` |
| Stage3 trainer | `a0780aa6892b694538de2265172e0691fe48cb425c2f2757d4d21c1b1f9ecd96` (`1c8d6e2e`) |
| Stage3 generation | `Amazon_2018_Instruments/Dec-07-2026_02-02-20` |
| Stage3 protocol | world_size 1, batch 4096, infer 512, 150 epochs, seed 42, beam 20 |
| Stage3 run time | 1,183.9 s |

Stage2 was dispatched with the official `stage2_start` path inside the existing
four-card L40S Slurm allocation (job 63580989, m3g109) because the login node
exposes one A100; the recipe was not narrowed to a single card. Stage3 ran on
the login node's single A100, exactly `world_size=1`.

## Stage2 metrics

- Three-code collision `0.153699` (gate `<0.40`), distinct trigrams `8,397`,
  distinct L2 prefixes `4,515`, occupancy `[97, 241, 219]`.
- L1 Hard ER `6.961158`, L1 positive/negative prefix hit
  `0.113515` / `0.016307`.
- L3 refinement gain `1.319355` bits; prefix entropies L1/L2/L3
  `6.2119 / 11.5633 / 12.8827`.
- Checkpoint rewrite: `original_differing_items=40`, `differing_items=0`,
  `same_l1=1.0`, `same_l3=1.0`.
- Orthogonal `R`: `max |RᵀR-I| = 3.099e-7`; OPQ center norm `0`.
- Gate diagnostics: quantisation error `0.037437` (band 0.035–0.100),
  effective rank `7.688` (limit 8.0); no warning.

## Stage3 result

| Metric | Value |
|---|---|
| n_eval | 24,772 |
| Recall@5 | 0.068020 (1,685 hits) |
| Recall@10 | **0.081301** (2,014 hits) |
| NDCG@5 | 0.059762 |
| NDCG@10 | 0.064012 |

Against the ten-mechanism reproduction bar `R@10 0.0845` (≈2,093 hits), the run
is `-79` hits / `-0.0032`; against the frozen behavioural baseline
`TIGER_2018_beh_rq` (`0.1036`, 2,566 hits) it is `-552` hits. No retrain and no
seed change were performed.

## Framework fix required for this arm

`tools/research/stage2/sid_quality.py` only walked `.embed` levels and therefore
rejected RQ-OPQ's valid 3-code SID (`1 codebook levels cannot encode a 3-code
SID`). It now reads `rq.opq.R`, `center`, and the two sub-codebooks and measures
the same hard reconstruction as `OPQ2Layer._code_level`. Regression test:
`tools/research/stage2/tests/test_sid_quality_opq.py` (compares against the
candidate's own OPQ layer). No change was made to the candidate tree or config.

## Artifacts

- Stage2 SID/checkpoint/export/binding: `results/stage2_RQ-VAE/_runs/stage2_0d911a1988e04b3c821864cd552111bf/TIGER_2018_rqopq_rq/result/`.
- Layer record: `results/stage2_RQ-VAE/TIGER_2018_rqopq_rq/stage2_metrics/1af7957df8969192c6136f99f48d621e2d8dda16282e7df2ad57e824b10356d7.json`.
- Stage3 generation: `results/stage3_T5Train/TIGER_2018_rqopq_rq/logs/Amazon_2018_Instruments/Dec-07-2026_02-02-20/`.
- Decode trace: `decode_trace.npz` + `decode_trace_table.csv` in that generation; replay `rank_mismatches=0`, R@10 reproduced as `0.08130146940093654`.
- R2 archive: **`r2:genrec/405/`** — six pieces: mechanism source + `archive_binding.json`, `item_sids.json`, `rqvae_best.pth`, `recall.json`, `decode_trace.npz`, `decode_trace_table.csv`.

