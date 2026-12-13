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

## Clean checkout / host-local assets

The target NPZ is intentionally not committed, but the target is **not**
self-contained in git: `assets/behavior_graph_2018/forward.npz` and
`results/research/issue956/graphrecip_k64_base_coords.npz` are also untracked
(local host inputs). On a clean checkout the target tests now `pytest.skip`
with the missing filenames instead of raising `FileNotFoundError`:

```text
host-local assets missing: assets/behavior_graph_2018/forward.npz,
results/research/issue956/graphrecip_k64_base_coords.npz
```

On the host, where both files are present, the target test rebuilds into
`tmp_path` and compares SHA/digest against the tracked identity. The identity
records `host_inputs` with both paths and SHA-256, plus `host_local=true` and
`git_reproducible=false`.

Portable host command (activate the project environment first):

```bash
python3 -m pytest stage2_RQ-VAE/TIGER_2018_graphrecip_v58_formanorth_rq/tests -q
```

## Independent audit

`V58Audit3` (independent read-only reviewer) returned **PASS** on M1-M5, the
curvature/residual/heat math, and the no-training boundary. Its E1 PASS is
**retracted**: E1 is host-local, not clean-checkout reproducible. Its recorded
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

## Disclosure: moved / beta

| field | value |
|---|---:|
| moved threshold | `1e-8` |
| mean displacement norm | `0.0229434` |
| beta=0 components | `218 / 235` |
| `rho(beta_C, mean degree_C)` | `0.681123` |
| `rho(t_C, mean degree_C)` | `0.177678` |

The edge-level orthogonality gate passes (`rho=0.0512592`); the component-level
beta/degree correlation is disclosed, not treated as a new gate.

## Gate

`quality_gate.status = PASS`; `t_constant=false`, `r_near_constant=false`,
`degree_equivalent=false`, `rank_degenerate=false`, `beta_too_high=false`,
`tl_too_large=false`, `inert=false`.
