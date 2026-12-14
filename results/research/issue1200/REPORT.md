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

- construction 70,979 edges; support edges present in construction 0;
  evaluation keys excluded 21,671.
- base 64,386 edges; filtered 6,593; low-curvature 2,116; `k=0`.
- groups 2/3 both 64,386 edges; equal edge count and uniform weight 1.0.
- group target SHA-256: `d4e59445...` (all three groups identical).
- offline recovery 19,093 / 19,093 / 19,093 pairs; R@10
  `0.009323 / 0.009323 / 0.009323` (diagnostic only).

## Verification

- full candidate: **51 passed in 7.61s** (`pytest_full.txt`)
- reference: **6 passed in 1.42s** (`pytest_reference.txt`)
- no-host candidate: **48 passed, 3 skipped in 8.38s** (`no_host_assets.txt`)
- #1196 full: **52 passed in 27.39s**; no-host: **48 passed, 4 skipped in 6.92s** (`issue1196/no_host_assets.txt`)
- #1197: **45 passed in 8.93s** (`issue1197/pytest_full.txt`)
- `model/*.py`: 4/4 byte-identical to the base; codebooks `256/256/256`.
- `#1196/#1197/#1199` receipt verification: pass.
- No Stage2/SID/Stage3/Stage4/R2/training/evaluation/replay.
