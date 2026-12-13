# Issue #1147 verdict

## Headline

`RETRIEVAL_CURVATURE_CLOSED`: signed reciprocal-graph `F_orth` Borda rerank
produced **2,135 hits@10** vs the frozen baseline **2,136**; the best of 600
degree-matched controls was **2,140**; `margin = -5`, pooled `p = 0.0831946755`.

## Acceptance table

| requirement | expected | actual | evidence | verdict |
|---|---:|---:|---|---|
| observed hits@10 strict | > 2,136 | 2,135 | `RERANK.json` | FAIL |
| margin vs 600 controls | >= 8 | -5 | `RERANK.json` controls.max | FAIL |
| pooled p | < 0.05 | 0.08319 | `RERANK.json` | FAIL |
| frozen dump reused | SHA `8f475f4a...` | exact | `rerank.py` load check | PASS |
| frozen graph reused | SHA `775f99b7...` | exact | `rerank.py` load check | PASS |
| no training/replay/tuning | required | none | `RUN_LOG.md` | PASS |
| reference/known-answer/mutation tests | required | 9 passed | `pytest.log` | PASS |

## Root cause and knowledge increment

- H1 (signed `F_orth` carries enough ranking signal) is **REFUTED**: it loses
  one net hit and does not beat any reasonable control floor.
- H2 (headroom is fallback artifact) remains **REFUTED** from #1146:
  beam-only headroom was 521.
- H3 (reciprocal graph too sparse) is **SUPPORTED**: only 34,710 of 473,704
  real candidate pairs have an edge; the prior is neutral for 438,994 pairs.
- The result is consistent with the pre-registered contract. No scalar,
  threshold, seed, sign, or fallback convention was tuned after observing it.

## Closing checks

1. Production rerank code implemented: **YES** (`rerank.py`, vectorized; `reference.py` independent).
2. Necessary tests executed: **YES** (9 passed; `pytest.log`, exit 0).
3. Required training: **NONE** (issue is inference-only); no Stage2/SID/Stage3/Stage4.
4. Infra boundary: **FROZEN**; only `results/research/issue1147/` changed.
5. Remaining authorized task: **NONE**; negative result is the issue outcome and
   the contract says close the retrieval-side curvature line.
