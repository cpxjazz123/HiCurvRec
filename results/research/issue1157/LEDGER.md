# Issue #1157 full variant ledger

Phase-1 baseline: L1 11,604; L2 3,732; L3 2,788; full 2,136;
`L2|L1=0.321613`, `L3|L2=0.747053`.

| variant | status | L1 | ΔL1 | L2 | L3 | full | Δfull | L3\|L2 | ΔL3\|L2 | Δfull/ΔL1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v51b | recorded | 9,716 | -1,888 | 2,814 | 2,255 | 1,776 | -360 | 0.801350 | +0.054298 | 0.191 |
| v52 | recorded | 10,024 | -1,580 | 2,889 | 2,464 | 1,957 | -179 | 0.852890 | +0.105838 | 0.113 |
| v53 | recorded | 8,589 | -3,015 | 2,521 | 2,159 | 1,725 | -411 | 0.856406 | +0.109354 | 0.136 |
| v54 | recorded | 10,605 | -999 | 3,286 | 2,588 | 2,013 | -123 | 0.787584 | +0.040531 | 0.123 |
| v56 | recorded | 10,143 | -1,461 | 2,872 | 2,368 | 1,879 | -257 | 0.824513 | +0.077460 | 0.176 |
| v57 | no Stage3 result | — | — | — | — | — | — | — | — | — |
| v58 | recorded | 9,074 | -2,530 | 2,658 | 2,141 | 1,708 | -428 | 0.805493 | +0.058440 | 0.169 |
| v59 | no Stage3 result | — | — | — | — | — | — | — | — | — |
| v59b | no Stage3 result | — | — | — | — | — | — | — | — | — |
| v59c | no Stage3 result | — | — | — | — | — | — | — | — | — |
| v60e | invalid | 10,791 | -813 | 3,143 | 2,490 | 1,982 | -154 | 0.792237 | +0.045184 | 0.189 |
| v60g | valid negative | 10,410 | -1,194 | 2,982 | 2,375 | 1,857 | -279 | 0.796445 | +0.049393 | 0.234 |

## Signature audit

- **L1 decreases**: true for all eight full runs.
- **L3|L2 increases**: true for all eight; observed Δ range **+0.040531…+0.109354**.
  The issue text's narrower `+0.029…+0.058` is **not reproduced across the full
  ledger**: v52 (+0.105838) and v53 (+0.109354) exceed it. The exact per-variant
  values are authoritative here.
- **`fullΔ ≈ 0.15 × L1Δ`**: directionally true but not a universal coefficient;
  observed ratio **0.113291…0.233668** (v60g highest).
- v57/v59/v59b/v59c have no Stage-3 `test_final` in the archive; they are
  recorded as first-stage-only, not as imputed results.

Machine-readable source: `LEDGER.json`; builder: `build_ledger.py`.
