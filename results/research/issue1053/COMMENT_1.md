## #1053 scope freeze — read-only, no training

- **Issue body sha256:** `09a079a2a0f229778bdf5b468659713bb5fcd15e11a6b63e363f966abd9a9731`
- **INFRA_MODE:** `FROZEN`. The issue contains no authorization to create or
  repair public infrastructure; it explicitly says "只读归档证据；不得运行
  Stage2/SID/Stage3/Stage4，不得训练".
- **Training decision:** no training. All numbers are recomputed from archived
  targets, SIDs, traces and run-source snapshots.

Frozen acceptance checklist:

| id | requirement |
|---|---|
| C1 | 5-motif diagnosis, complete numbers, at least one distinguishable signal (or explicit "none") |
| C2 | pre-registered thresholds + OFF/ON table; OFF bitwise Euclidean |
| C3 | no motif names / per-motif switches; no test-hit tuning |
| C4 | read-only scripts/unit tests pass; `model/*.py` 20/20; target unchanged |
| C5 | no Stage2/SID/Stage3/Stage4/training |
| C6 | evidence under `results/research/issue1053/`; close awaiting white-box review |

Evidence directory: `results/research/issue1053/`.
