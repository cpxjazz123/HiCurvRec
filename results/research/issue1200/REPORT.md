# Issue #1200 report

## Fixed

- Candidate and reference use the exact Balanced Forman formula:
  `F=2/du+2/dv-2+(2/q)*(s1+s2-1)+(1/p)*s1`.
  Exact truth: C4 `0`, triangle `0.5`, bridge `-4/3`.
- `construction_graph` is built only from `train.parquet` rows before each
  user's last two rows. Every evaluation undirected key is excluded and
  asserted absent; support/evaluation keys are disjoint. Support uses the
  penultimate row, recovery the final row; history length with row order is the
  deterministic split.
- Group 2/3 selected only positive-support filtered edges below the low
  curvature quantile; zero-support edges never qualify. The real sparse
  matrices are asserted to contain the declared backfill edges at weight 1.0.
- Receipt manifests for #1196/#1199/#1197 now include the changed candidate
  and test sources; #1197's close comment duration is `8.93s`, matching its
  canonical log.

## Host results

- construction 73,083 edges; support edges present in construction 2,104;
  evaluation keys excluded 21,671.
- base 67,125 edges; filtered 5,958; low-curvature 1,854; `k=9`.
- groups 2/3 both 67,134 edges; equal edge count and uniform weight 1.0.
- group target SHAs: `83907f3f...`, `156858b2...`, `4f6dbb74...`.
- offline recovery 19,237 / 19,253 / 19,237 pairs; R@10
  `0.011540 / 0.009921 / 0.011696` (diagnostic only).

## Verification

- full candidate: **51 passed in 7.61s** (`pytest_full.txt`)
- reference: **6 passed in 1.42s** (`pytest_reference.txt`)
- no-host candidate: **48 passed, 3 skipped in 8.38s** (`no_host_assets.txt`)
- `model/*.py`: 4/4 byte-identical to the base; codebooks `256/256/256`.
- `#1196/#1197/#1199` receipt verification: pass.
- No Stage2/SID/Stage3/Stage4/R2/training/evaluation/replay.
