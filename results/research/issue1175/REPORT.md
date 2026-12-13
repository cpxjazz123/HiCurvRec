# Issue #1175 - v63 preflight/receipt alignment

## Fixed

- `REAL_GRAPH_PREFLIGHT.json` now distinguishes:
  - `T_kappa` moved rows: `1,580`;
  - final `T63` moved rows: `72`;
  - final `T63` relative norm: `0.06066315648260001`.
- `V63_HYPOTHESIS.md` and the real-graph test agree with the JSON exact values.
- `MODULE_CHECKS.json` / `source_hashes.txt` / `TOOL_CHAINS.json` were refreshed
  on the same files; `.log` and `.txt` are identical (`SHA-256` equality).
- `TOOL_CHAINS.json` Stage3 final-test fields now point to the existing
  `results/research/issue1170/test_final.json`.
- Added the spectral-overflow counterexample: a constructed `lamk > 2.0 + 1e-10`
  must raise `ValueError`.

## Verification

- `pytest results/research/issue1172/tests/test_v63_operator.py -q`: **11 passed**.
- No Stage2/SID/Stage3/Stage4 training or evaluation.
- No tuning, threshold scan, rerank/postprocess, Stage4/R2.

## Boundary

v62 remains frozen; v63 is still a hypothesis/prototype, not a training run.
