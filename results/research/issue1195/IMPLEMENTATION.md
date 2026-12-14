# Issue #1195 implementation

## Mechanism

- Candidate: `stage2_RQ-VAE/TIGER_2018_graphm4_cycleweight_rq`.
- For every original undirected edge `u--v`, count edges between
  `N(v) \\ {u}` and `N(u) \\ {v}`.  This is the number of 4-cycles containing
  `u--v`; it is exact on graphs with chords because the two endpoints are
  excluded explicitly.
- Keep only edges with count `>= 1`; set the undirected edge weight to that
  count.  The matrix is symmetrized with `maximum(W, W.T)` and diagonal zeros.
- The existing m4 normalization `S = D^-1/2 W D^-1/2`, `G = S + 0.5 S^2`,
  rank-32 SVD, standardization and trainer readout are unchanged.
- No motif-name or per-item switch; no Stage3 rerank or inference postprocess.

## Target

`results/research/issue1195/cycle_motif_coords.npz`

- original edges: 115,364
- cycle edges: 113,130
- valid nodes: 9,755
- masked nodes: 167
- weight min / median / max: 1 / 88 / 16,259
- target SHA-256: `ae5eafa3d90fa8daa8cf98233b684a72ac56aec219c58d56c1a650bfea5121c0`
- target digest: `1160ea717ad1337d1e05868168fe0011cc16dd042c01b2bfc0dc99dc961e1f02`

## Boundaries

- `model/*.py` is byte-identical to the frozen m4 base tree.
- No Stage2/SID/Stage3/Stage4/R2/training/evaluation/replay was executed.
- The original diagonal m4 base tree and its evidence were not modified.
