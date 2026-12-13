# Issue #1140 contract - v58 formal single-card Stage2/3

## Frozen identity

- code: `4a2d522ca6f157651641b82638407edd8894a83b`
- v58 formanorth target SHA `e49da2f50b9d...`, digest `6b9dea94000f...`, gate PASS
- host inputs: forward `775f99b7...`; Phase1 coords `e0bb9189...`
- `model/*.py` git blobs: `ca813d11d3`, `23ec666595`, `2419560dfc`, `a8550ebebf`
- No mechanism/tree edits after launch.

## Stage2

- single card, world_size 1, per-rank batch 1024, gradient accumulation 4, global 4096
- 1000 epochs, seed 42, KMeans `random_state=42`, codebooks 256/256/256
- graph weight ramp 501-1000, final 0.02
- target-only; no early stop, no tuning, one run.

## SID gate

- three-code collision `<0.40`; `stage2_changed=0` after Stage3.
- layer record at `results/stage2_RQ-VAE/<arm>/stage2_metrics/<sid_sha>.json`.

## Stage3

- single card, 150 epochs, seed 42, beam 20, `GENREC_COUNT_ONLY=1`
- no replay, no Stage4, no R2, no multi-seed, no tuning.

## Decision

- Primary: `recip full > 2,136` -> only then open m3 gate B (`>=1,778`).
- If `full <= 2,136`: stop this version; diagnose L1/L2/L3, no new curve formula/tuning.
