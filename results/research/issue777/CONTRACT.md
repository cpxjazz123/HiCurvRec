# Issue #777 contract — K_geo v9 + stable SVD on graphwedge (no training)

**INFRA_MODE = FROZEN.** The issue authorizes implementation and unit/DDP checks only:
no Stage2, no SID export/admission, no Stage3, no Stage4.

## Locked sources and scope

- Copy origin: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq` (file-by-file).
- Candidate: `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v9_rq`.
- `model/*.py` byte-identical to the copy origin.
- Kernel formula reused verbatim from #770 v9:
  `z = Σ_k (c_k/Σ_j|c_j|)(1 − r_k²) + 0.5(1 − mean r²)`, `K = exp(g·tanh z)`; no lookup table.
- Stable SVD reused from #751 `zero_diag.py` and the canonicalising
  `graphcoord.truncated_svd` (relative-gap groups `< 0.01`, projection
  `1 + 0.5 sin(2πi/n)`).
- Calibration: `results/research/issue572/motif_wedge_curvdiff_coords.npz` and
  `curvdiff_stats.json` (`zero_curvature` gain reference); no new fitting, no motif branch.

## Acceptance mapping (implementation-only issue)

| id | requirement | evidence |
|---|---|---|
| C1 | directory, baseline SHA, copy manifest, per-file SHA, mechanism diff, frozen input SHA; `model/*.py` zero diff; canonical `target_identity.json` keys and actual `c/Σ|c|` weights | `results/research/issue777/PROVENANCE.json`, tree `target_identity.json` |
| C2a | zero curvature (`Σ|c| = 0` or `g = 0`) returns `K ≡ 1` and is bit-identical to `GW.build_arrays` | `tests/test_geokernel_v9_wedge.py::test_zero_curvature_end_to_end_matches_graphwedge_bitwise` |
| C2b | curvature/gain only from the frozen wedge curvdiff calibration | `geokernel_v9_wedge.load_calibration`; real target identity |
| C2c | `K > 0`, finite, bounded, zero diagonal, crossing-zero continuity `±1e-6` | kernel tests + `weighted_adjacency` self-loop test |
| C3 | full unit suite and real `world_size=4` DDP smoke | pytest output + DDP log |
| C4 | no training started | no `stage2_*` run, no SID, no Stage3/4 artifacts for this arm |

## Failure semantics

Implementation/numeric defect → repair inside the tree, rerun affected tests. A passing write-up
with missing test evidence is not completion.
