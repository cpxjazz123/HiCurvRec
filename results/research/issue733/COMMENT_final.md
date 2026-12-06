Completed #733 with the fixed aligned snapshot.

- Stage2 run `stage2_23ec79cc330d43f0b677117d7e6df49e`: single-card, 1000 epochs, batch 4096; SID `e7077307…`, checkpoint `d938c89e…`; three-code collision **0.7958073**, occupancy **57/60/194**, full SID unique 9,922 (row width 4); independent reload `same_l1=1.0`, `same_l3=1.0`, `differing_items=0`.
- Stage3 generation `Dec-06-2026_15-28-08`: fixed snapshot `9956a50d`, trainer `a0780aa6…`, beam `22632b0c…`; single GPU, batch 4096, infer 512, 150 epochs, seed 42, beam 20; collision waiver `true`.
- Result: **1,982 / 24,772**, Recall@10 **0.0800097**, Recall@5 0.0662038, NDCG@10 0.0610716; Stage3 checkpoint `72192553…`.
- `audit_ten.py`: 10/10 `ALIGNED`, GRIT evidence `4e84df58a52b__89025595906a__issue731.json`.
- Artifact limitation: fixed snapshot predates in-test decode-trace generation, so no `decode_trace.npz`/`decode_trace_table.csv`; no replay/backfill was performed. `predictions/` and `test_final.json` are present.

Evidence: `results/research/issue733/`.
