# Issue #1147 mutation checks

Executed with `python3.10 -m pytest results/research/issue1147/tests/test_mutation.py -q`
(all three mutations are caught):

| id | mutation | observed | mutated | caught |
|---|---|---:|---:|---|
| M1 | negate every `F_orth` value (flip prior direction) | 2,135 | 2,132 | yes |
| M2 | remove all reciprocal edges (identity prior) | 2,135 | 2,136 | yes |
| M3 | treat fallback slots as beam candidates and attach them to a real edge | 2,135 | 2,138 | yes |

M1/M2/M3 are validation mutations only; they were not used to select the
reported mechanism. The pre-registered observed run remains 2,135 hits.
