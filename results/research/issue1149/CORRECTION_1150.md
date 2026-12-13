# Correction by Issue #1150

The `INERT_READOUT` verdict in this directory used the **absorbed** fraction
`1 - ||Delta - W*r|| / ||Delta||` against a `>=0.10` gate. Issue #1150 found
the polarity inversion: the contract requires the **non-absorbable** fraction
`||Delta - W*r|| / ||Delta|| >= 0.10`.

Corrected measurements:

- first-minibatch non-absorbable ratio: **0.935578**
- first-1,024-valid-item non-absorbable ratio: **0.903233**
- status: **PASS**, `inert=false`
- `P0Delta`: **9.18e-19** (float64)
- tests: **12 passed**
- all module hashes recomputed in `MODULE_CHECKS.json`

This correction supersedes the earlier `INERT_READOUT` text. The authoritative
result is in `results/research/issue1150/`.
