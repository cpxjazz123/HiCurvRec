Issue #1201 corrections applied without training.

- Construction excludes both support and evaluation edges; hard assertions verify zero overlap.
- Rebuilt groups: k=0, 70,979 construction edges, support overlap 0, evaluation overlap 0.
- Group 3 target SHA-256 `d4e594456cd8aed80b516a5e44fd030665add276d5a00391bc5b4d0e423973d0`.
- #1196 51 passed in 7.61s; no-host 48 passed, 3 skipped in 7.49s.
- #1197 45 passed in 8.93s; no-host 44 passed, 1 skipped in 9.17s.
- No Stage2/3/4, SID export, evaluation, replay or training.
