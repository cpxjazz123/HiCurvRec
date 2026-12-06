Completed #737 under the fixed aligned snapshot.

- Stage2 run `stage2_e2efdce3ff5b4ba0b03e5bfaa7ba7d4b`: single-card, 1000 epochs, batch 4096; SID `11f3560f…`, checkpoint `a049e3f9…`; three-code collision **0.4226970** (waived for Stage3), occupancy **60/93/256**, full SID unique 9,922 (row width 4); reload `same_l1=1.0`, `same_l3=1.0`, `differing_items=0`.
- Stage3 generation `Dec-06-2026_16-35-49`: fixed snapshot `9956a50d`, trainer `a0780aa6…`, beam `22632b0c…`; single GPU, batch 4096, infer 512, 150 epochs, seed 42, beam 20; collision waiver `true`.
- Result: **1,877 / 24,772**, Recall@10 **0.0757710**, Recall@5 0.0646698, NDCG@10 0.0599161; Stage3 checkpoint `94bb506a…`.
- `audit_ten.py`: **10/10 ALIGNED** (Rotation evidence `7e92c727cb39__1a236440215c__issue736.json`).
- Artifact limitation: the fixed snapshot predates in-test decode tracing, so no `decode_trace.npz` / `decode_trace_table.csv`; no replay/backfill. `predictions/` and `test_final.json` are present.

Evidence: `results/research/issue737/`. No tuning or repeat training.
