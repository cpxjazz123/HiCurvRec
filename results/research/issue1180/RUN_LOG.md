# Issue #1180 run log

- Candidate: `stage2_RQ-VAE/TIGER_2018_graphrecip_v63_clcs_rq`
- Formal Stage-2 run: `stage2_93bd8c735c2842d68e795cf0799e273f`
- Launch: single visible GPU (`[warm fork] stage2 single-card`), global batch 4096
- Budget: 1000 epochs, seed 42; no early stop, no tuning
- Result: 1000 epochs completed; export gate failed
  `v63 cell-locked SID extension failed to make item codes unique`
- Raw unique: 5191/9922; collision 0.476819
- Occupancy: L1 195 unique / max 1161; L2 233 / 707; L3 209 / 873
- Evidence: `stage2_completion_receipt.json`, `stage2_last_metrics.jsonl`,
  `stage2_head.json`, immutable run under
  `results/stage2_RQ-VAE/_runs/stage2_93bd8c735c2842d68e795cf0799e273f/`
- Not run: Stage 3, Stage 4, R2, replay, rerank, postprocess
