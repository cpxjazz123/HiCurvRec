# Issue #1121 run log

- Read issue #1121; `INFRA_MODE=FROZEN` (no Infra authorization in body).
- Copied the frozen `euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq` to
  `stage2_RQ-VAE/TIGER_2018_graphrecip_v50_nonzeroheat_rq`.
- Implemented `nonzero_heat.py`: full Laplacian spectrum, zero tolerance
  `1e-8`, zero weights exactly 1, nonzero weights `exp(-t*lambda)`, active
  top-64 nonzero modes, rank 32.
- Built target in 12.4 s; identity counts: zero 235, nonzero 1817,
  selected 64; nonzero weights `0.2418..0.9927`.
- Added `tests/test_nonzeroheat.py`; target/wiring tests pass; full tree:
  `69 passed`.
- No Stage2/SID/Stage3/Stage4/R2/training.
- Whitebox: PASS for first stage; see `WHITEBOX.md`.
