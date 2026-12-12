# Issue #1130 whitebox

- Copied from `stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq`; no
  Phase 1/v51b/v52/v53 result path is written.
- `L=D-A` is symmetric and PSD; `L 1=0`; `H_t 1=1`.
- `P0=11^T/n`; `P0 H_t=P0`; `P0 Z'=P0 Z` (max `1.78e-14`, including after
  standardisation).
- `beta=0` returns `Z` bitwise; zero-curvature gate returns Phase 1 arrays bitwise.
- 235 components; valid 2,052; rank 32; beta in `[0,1)`.
- `model/*.py` 4/4 byte-identical; codebook `(256,256,256)`.
- Source scan has no `W⊙K`, edge construction, old zero-mode path, or
  Stage2/SID/Stage3 entry.
- Full tree tests `73 passed`; no training was run.
