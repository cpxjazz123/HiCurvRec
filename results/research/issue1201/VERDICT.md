# Issue #1201 verdict

| Requirement | Result | Evidence |
|---|---|---|
| Exclude support and evaluation from construction | PASS: 0 / 0 intersections | `groups_stats.json`, `pytest_full.txt` |
| Rebuild #1196 groups and hashes | PASS: construction 70,979; group target `d4e59445...` | `groups_stats.json` |
| Align report durations | PASS: full 6.81s; reference 1.69s; no-host 7.32s | logs |
| Scope | PASS: no training/eval/Stage2/3/4/R2/replay | logs |
| Model/codebook unchanged | PASS: 4/4 and 256/256/256 | candidate check |

The k=0 host result is intentional: every positive support edge is now removed
from construction, so no supported filtered edge remains.  This is a structural
isolation correction, not a new mechanism claim.
