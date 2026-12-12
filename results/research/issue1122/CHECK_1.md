# Check round 1 (Stage2 + Stage3 protocol)

- C1 source/target lock: PASS; target SHA/digest match issue #1121.
- C2 Stage2 single-card 1000 epochs: PASS; trainer log `world_size=1`, `global_batch=4096`, exit 0.
- C3 Stage2 SID/metrics/binding: PASS; collision `0.055936`, layer record and archive binding hashed.
- C4 Stage3 launch: PASS; single-GPU, protocol 150/NO_EVAL/SKIP_TEST/SEED 42/BEAM 20,
  COUNT_ONLY harness.
- C5 final metrics: NOT_RUN until test_final.json.
- C6 one run/no Stage4/R2/replay: PASS (one abort before epoch 500, no evaluation; official run is 1e9b...).
- C7 commit/push/close: NOT_RUN.
