# Issue #600 contract — RQ2 geometry for FFL and reciprocal motifs

Mode `FROZEN`/offline. Reuse the `#550` corrected CurvDiff and the exact `#551/#553` protocol:
4×8-d blocks, rank 32, zero-curvature initialization, 3000 steps, 131072 pairs, 0.2 held-out,
same regularization, sampling, optimizer and isotropic output. Only motif source, identity and
output path change. No Stage2/3 training, no T5, no public Infra or asset modification.

Inputs: frozen 2018 forward graph (`assets/behavior_graph_2018/forward.npz`), item map, metadata,
train parquet. Teacher graph for `G=S+0.5S²` is the original `graphffl.py` / `graphrecip.py`
motif matrix; the copied `curvdiff_ffl.py` / `curvdiff_recip.py` differ from `#553` only in the
motif import and the five-tuple unpack.

## Acceptance
- Three variants (`svd32`, `c=0`, adaptive) for each motif, raw and isotropic audits.
- Five-motif unified table with coverage, effective nodes, Audit Loss, curvatures, raw/isotropic
  log distortion, relative error and Spearman.
- Reproducible commands, hashes, logs and tests; report both positive and negative outcomes.
