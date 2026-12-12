# Check 1 - v51b launch

- preflight SHA/digest/identity/graph/model/codebook: PASS (`PREFLIGHT.json`).
- Stage2 single-card 1000 epochs: PASS; collision `0.0450514009`; graph ramp active 501-1000.
- Stage2 metrics/archive binding: PASS (`ad2a0fb9...`, `336e29a8...`).
- Stage3 launch: PASS; single-GPU, 150/NO_EVAL/SKIP_TEST/SEED 42/BEAM 20, COUNT_ONLY.
- final metrics: NOT_RUN until Stage3 final.
