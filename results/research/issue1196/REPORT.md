# Issue #1196 report: Balanced Forman bottleneck backfill (Stage-2 only, no training)

## Pipeline

- Exact Balanced Forman curvature:
  `F=2/du+2/dv-2 +(2/q)*(s1+s2-1)+(1/p)*s1`, `p=min(du,dv)`,
  `q=max(du,dv)`, `s1` triangles, `s2` simple 4-cycles; `min degree <=1` gives 0.
- Construction uses train rows before each user's last two rows and excludes
  **both** support and evaluation edge keys. Assertions enforce zero intersection.
- Support/evaluation slices are disjoint and train-only; evaluation keys are
  removed from the construction graph.
- Host k=0: no positive-support low-curvature edge survives construction
  isolation. Groups 2 and 3 therefore equal group 1; the code does not fabricate
  zero-support backfills.

## Host results

- construction 70,979 edges; support overlap 0; evaluation overlap 0;
  evaluation keys excluded 21,671.
- base 64,386 edges; filtered 6,593; low-curvature candidates 2,116; k=0.
- group 1/2/3 target SHA-256 `d4e594456cd8aed80b516a5e44fd030665add276d5a00391bc5b4d0e423973d0`.
- offline recovery: 19,093 pairs; R@10 0.009323; mean rank 5.303.
- No Stage2/SID/Stage3/Stage4/training/evaluation/replay.

## Verification

- `python3.9 -m pytest tests -q`: **51 passed in 7.61s**
- no-host: **48 passed, 3 skipped in 7.49s**
