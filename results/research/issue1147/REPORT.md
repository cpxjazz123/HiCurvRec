# Issue #1147 report - signed F_orth Borda rerank (negative)

**Verdict: `RETRIEVAL_CURVATURE_CLOSED`.** The observed rerank does not beat
the frozen Phase 1 baseline and fails every acceptance gate.

## Inputs (reused, not re-exported)

| item | value |
|---|---|
| dump | `results/research/issue1146/export/candidate_dump.jsonl` |
| dump SHA-256 | `8f475f4a...` |
| graph | `assets/behavior_graph_2018/forward.npz`, SHA `775f99b7...` |
| checkpoint / SID | `e9d01a7f...` / `221404d6...` |
| queries | 24,772 |
| reciprocal edges / valid nodes | 3,578 / 2,052 |

## Coverage

| count | value |
|---|---:|
| real candidate slots | 473,704 |
| fallback slots | 21,736 |
| real candidate pairs with a reciprocal edge | 34,710 |
| real candidate pairs without an edge (neutral) | 438,994 |

The prior is therefore neutral for ~92.7% of real candidate pairs.

## Observed result

| item | hits@10 |
|---|---:|
| Phase 1 no-rerank baseline | 2,136 |
| observed signed F_orth centered Borda | **2,135** |
| best of 600 degree-matched controls | 2,140 |
| control mean | 2,130.6683 |
| margin (observed - max control) | **-5** |
| pooled p | **0.0831946755** |
| control exceedances >= observed | 49 / 600 |

## Gates

| gate | required | actual | pass |
|---|---:|---:|---|
| observed > baseline | > 2,136 | 2,135 | no |
| margin >= 8 | >= 8 | -5 | no |
| pooled p < 0.05 | < 0.05 | 0.08319 | no |

All three fail -> `RETRIEVAL_CURVATURE_CLOSED`. No tuning, seed search,
re-export, dump selection, Stage2/SID/Stage3/Stage4 training, replay, or R2.

## Reproduction

```bash
python3.10 results/research/issue1147/run_rerank.py
python3.10 -m pytest results/research/issue1147/tests -q
```

`run_rerank.py` exits 1 because the scientific gate fails; that is the expected
negative-result exit, not an execution failure. `RERANK.json`, `rerank.log`,
`pytest.log` and `CONTRACT.md` are the evidence.
