# Issue #1060 report — v25 L1-preserving two-scale edge weights (implementation only)

## What was built

One new active pilot tree:
`stage2_RQ-VAE/TIGER_2018_graphrecip_v25_l1preserve_active_rq`, copied
file-by-file from `stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq`.

New module `v25_edgeweight.py`:

- manifold scalar `c_i` from the frozen Phase 1 chart (unchanged from v24);
- motif-independent mutual-top-k local/long-range partition (`k=64`);
- local edges keep `w'=w`; long-range edges use `exp(g*tanh(c_i*c_j))`;
- zero branch returns the frozen Phase 1 target bitwise and skips the builder.

Trainer wiring is minimal: `import v25_edgeweight as EW`,
`EW.build_v25_target(...)`, and `edge_weight` in `graphcoord_summary.json`.

## Evidence

| item | result | path |
|---|---|---|
| candidate tests | **82 passed** | `tests/pytest.log` |
| model byte identity | **4/4** | `TREE_MANIFEST.json` |
| active tree discovery | visible once | `TREE_MANIFEST.json` |
| frozen target | unchanged sha256 | `TREE_MANIFEST.json` |
| gloo DDP world=4 | `DDP_OK world=4` | `smoke/ddp.log` |
| single-card CUDA | `CUDA_OK` | `smoke/cuda.log` |
| ON identity | local >0, long-range >0, `kernel_local_all_one=true` | `test_v25_zero_target_recip.py` |
| mutation set | 5/5 caught | `tests/test_v25_mutations.py` |
| independent reference | matches production | `tests/test_v25_reference.py` |

## Not run

No Stage2, SID export, Stage3, Stage4, R2, replay, second seed, or other motif.
This issue is implementation-only by its own text.


ON target digest: `e676d3cb0b6d839db3fa2a773cd77efd6389de72b8208f7f3fe5858ec058bcfb` (live weighted motif builder; differs from the binarised v24-style target `7ec0952a...` and from frozen `49c1d01c...`).
