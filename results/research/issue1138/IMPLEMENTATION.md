# Issue #1138 implementation

## Tree

`stage2_RQ-VAE/TIGER_2018_graphrecip_v58_formanorth_rq`, copied from
`stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq`.

Only the mechanism surface changed:

- `formanorth.py`: standard `F`, degree-pair residualization, component heat,
  identity, diagnostics and gate.
- `tests/test_formanorth.py`: target tests, residual/truth-table tests,
  unorthogonalized mutation test and clean-checkout rebuild test.
- `train_rqvae.py`: target path/import and hard refusal when the identity
  quality gate is not `PASS`.

`model/*.py` is byte-identical to the base tree (4/4); codebook remains
`(256, 256, 256)`.

## Identity / artifact

- target: `results/research/issue1138/target/motif_recip_formanorth_coords.npz`
  (not committed; reproducible builder)
- tracked identity: `results/research/issue1138/TARGET_IDENTITY.json`
- `target_path_rel` is recorded alongside the absolute path.
- `quality_gate.status = PASS` before `save_target` writes anything.
- trainer rejects a non-PASS identity before constructing `GraphTarget`.

## Gate fixes carried from #1137

- M1: rank scope is explicit `size >= 8`; `excluded_rank_coverage`,
  `rank_scope_min` and node-weighted rank violation coverage are recorded.
- M2: `t_constant` is a fail-closed gate field.
- M3: `save_target` raises on `FAIL`; trainer refuses non-PASS identity.
- M4: the unorthogonalized control is a real mutation test; the old vacuous
  constant assertion was removed.
- M5: displacement per component, beta-nonzero item coverage, and excluded
  rank coverage are emitted.
- E1: the target NPZ and its two base inputs are host-local/untracked. On a
  clean checkout tests skip with the missing filenames; the identity records
  both base paths and SHA-256, `host_local=true`, `git_reproducible=false`.
