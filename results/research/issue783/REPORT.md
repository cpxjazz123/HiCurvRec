# Issue #783 — HyperVQ full Stage2/Stage3 record

## Fixed identity

- Candidate: `stage2_RQ-VAE/reproduce/TIGER_2018_hypervq_rq`.
- Authorization HEAD: `feaed30098f5772cfe6d5ec9ecadd8ca2d785216` (source implementation `e4ca3ed8707f`).
- Config SHA-256: `49ada7707108bab0981d5821db66e6a70ed766cc89e9319f12f2d64fdd98420d`.
- Stage2 run: `stage2_85db9927761946b7a8a624e07db0cd6e`.
- Source digest: `3c80676ddbfed8c76c9e3f470782b20dbef283c0bb150a5b0cd977f299c6cbf1`.
- Stage2: 4 ranks, 1000 epochs, batch per rank 4096, seed 42, exit 0.
- SID: 9,922 items, SHA-256 `a19be80fa599b138ca1878314e9a1a95acf2d57497f4259753ad2e7437fe15df`.
- Stage2 checkpoint: SHA-256 `2578e47b46f829585b8a5518aa3b9b4dbf614aa49fd3d7d3c5ecddd553fe8210`.
- Stage2 export: `original_differing_items=614`, `differing_items=0` after official checkpoint rewrite, `same_l1=same_l3=1.0`.

## Stage2 result — collapsed L1 and near-zero L2/L3 representatives

The fixed version trained to completion but the SID collapsed:

| Metric | Value |
|---|---:|
| Three-code collision | `0.542935` |
| Distinct trigrams | `4,535` |
| Distinct L2 prefixes | `253` |
| Codebook occupancy (L1/L2/L3) | `[1, 253, 253]` |
| Prefix entropy bits L1/L2/L3 | `0.0 / 7.4117 / 11.4302` |
| L1 Hard ER | `1.0` |
| L1 positive / negative prefix hit | `1.0 / 1.0` |
| L3 refinement gain bits | `4.0186` |
| Quantisation error | `0.001522` (below 0.035 diagnostic band) |
| Effective rank | `13.943` (above 8) |

Checkpoint `(a_k, r_k)` are finite, but L2/L3 `r_k` collapsed to
`[-1.54e-4, 1.07e-4]`; their code-vector norms are about `1.6e-5` and `2.0e-5`.
The exported SID therefore carries almost all information in the single L1 code,
with L2/L3 indices effectively uninformative. Per the issue, the metrics are kept
as-is; no mechanism change, no parameter change, and no retrain.

Stage3 was still dispatched once with the issue's explicit collision waiver
(`collision_gate_waived=true`, `0.5429 >= 0.40`) so the collapsed arm has a
recorded recall; that result must not be read as a healthy mechanism score.

## Stage3

- Generation: `Amazon_2018_Instruments/Dec-07-2026_03-22-52`.
- Protocol: single A100, `world_size=1`, batch 4096, infer 512, 150 epochs, seed 42, beam 20; trainer SHA-256 `a0780aa6892b694538de2265172e0691fe48cb425c2f2757d4d21c1b1f9ecd96`; collision waiver recorded (`collision_gate_waived=true`).
- Result: n_eval 24,772; R@5 `0.065558` (1,624 hits); R@10 **`0.074641`** (1,849 hits); NDCG@5 `0.059355`; NDCG@10 `0.062272`.
- R@10 is below the ten-mechanism bar `0.0845` and below the pure/behavioural baselines; no retrain or seed change. The result belongs to the collapsed SID and is an out-of-gate diagnostic, not a healthy-mechanism score.
- Decode trace: `decode_trace.npz` + `decode_trace_table.csv`; replay `rank_mismatches=0`, R@10 reproduced exactly.
- R2 archive: **`r2:genrec/406/`** six pieces (`TIGER_2018_hypervq_rq/` source, `item_sids.json`, `rqvae_best.pth`, `recall.json`, `decode_trace.npz`, `decode_trace_table.csv`).

## Evidence

- Layer record: `results/stage2_RQ-VAE/TIGER_2018_hypervq_rq/stage2_metrics/a19be80fa599b138ca1878314e9a1a95acf2d57497f4259753ad2e7437fe15df.json`.
- Stage2 source/checkpoint/binding: `results/stage2_RQ-VAE/_runs/stage2_85db9927761946b7a8a624e07db0cd6e/TIGER_2018_hypervq_rq/result/`.
- Alignment evidence (already ALIGNED, 12/12 behaviours): `results/research/issue354/mechanism_evidence/TIGER_2018_hypervq_rq/alignment/e4ca3ed8707f__49ada7707108__arXiv_2403_13015.json`.
