# Issue #1138 whitebox

## Local checks

| check | evidence |
|---|---|
| target build | `build_target.py` exit 0, 50.4 s, gate PASS |
| target tests | `pytest .../tests/test_formanorth.py -q` -> **12 passed** |
| full tree | `pytest .../tests -q` -> **76 passed** |
| model parity | `cmp` of `__init__.py`, `layers.py`, `model.py`, `utils.py` -> 4/4 identical |
| codebook | `(256, 256, 256)` |
| training | not run |

## Clean checkout

The target NPZ is intentionally not committed. `test_target_is_reproducible_without_committed_npz`
rebuilds the target into `tmp_path` and compares both the file SHA and the content
digest against the tracked `TARGET_IDENTITY.json`; no test reads a host-only
target path. `TARGET_IDENTITY.json` records both `target_path` and
`target_path_rel`.

Clean command:

```bash
/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 -m pytest \
  stage2_RQ-VAE/TIGER_2018_graphrecip_v58_formanorth_rq/tests -q
```

## Independent audit

`V58Audit3` (independent read-only reviewer) returned **PASS** on E1, M1-M5,
the curvature/residual/heat math, and the no-training boundary. Its recorded
caveats:

1. `rank_scope_min=2` for 3/4 size>=8 components; node-weighted violation is
   3.31% <=5%. Reported, not hidden.
2. The zero-gate branch initially lacked M5 fields; fixed by adding the same
   disclosure fields (`rank_scope_component_ranks`, `excluded_rank_coverage`,
   `beta_nonzero_coverage_items`, `displacement_norm_per_component`,
   `distinct_r_values`, etc.). The normal target path is unchanged; the
   auditor rechecked the patched branch and confirmed **caveat 2 resolved** with
   the overall verdict still PASS.
3. The committed identity contains an absolute path plus `target_path_rel`;
   tests do not use it.
4. Rebuild needs the repository's canonical `assets/behavior_graph_2018/forward.npz`
   and `results/research/issue956/graphrecip_k64_base_coords.npz`; both are
   inputs owned by the frozen graph contract.

## Gate

`quality_gate.status = PASS`; `t_constant=false`, `r_near_constant=false`,
`degree_equivalent=false`, `rank_degenerate=false`, `beta_too_high=false`,
`tl_too_large=false`, `inert=false`.
