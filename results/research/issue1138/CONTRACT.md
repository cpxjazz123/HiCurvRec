# Issue #1138 contract - degree-orthogonalized Forman target

## Scope / mode

- `INFRA_MODE = FROZEN`: only the v58 mechanism tree, its tests and evidence may change.
- Target-only + unit tests. No Stage2, SID export/admission, Stage3, Stage4, R2, replay, training or tuning.
- Fixed graph/items/train; no `W⊙K`, edge-weight update, graph construction, or inference-time post-processing.
- Source tree copied from `stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq`.

## Frozen math

```text
F(e)      = 4 - d_i - d_j + 3 T(e)
stratum   = (min(d_i,d_j), max(d_i,d_j))
F_orth(e) = F(e) - mean{F(e') : stratum(e') = stratum(e)}
          = 3 (T(e) - mean{T(e') : same stratum})
s         = mean_e |F_orth(e)|
Fhat      = F_orth / s                         # signed
r_C       = clip(mean_{e in C} Fhat, -1, 1)
t_C       = exp(-1) exp(-r_C)
beta_C    = |mean_{e in C} Fhat| / (1 + |mean|)
L_C       = D_C - A_C, P0_C = 11^T/n_C
Z'_C      = (1-beta_C) Z_C + beta_C exp(-t_C L_C) Z_C
```

`F_orth` is exactly the within-stratum triangle deviation because the degree
term is constant within a stratum. `s=0` or all-zero residual selects the
Phase1 zero-gate bitwise. `beta_C=0` is Phase1 bitwise for that component.

## Hard gates

| gate | threshold |
|---|---:|
| `|Spearman(Fhat_orth, d_i+d_j)|` | `<= 0.3` |
| `moved_fraction` | `>= 0.05` |
| `t_C` variance | `> 0` |
| `distinct_r_values` | `>= 3` (fail-closed `r_near_constant`) |
| rank `H_t Z_C >= 8` on components with `size >= 8` | node-weighted violation `<= 5%` |
| `beta_C` | `<= 0.9` |
| `t_C * lambda_2` | `<= 20` |
| zero-mode `P0 Z' = P0 Z` | `< 1e-10` |

Rank scope is explicit: rank 8 is only required for components with at least 8
nodes; excluded coverage (`size<8`) is reported. A failure of any gate makes
`quality_gate.status = FAIL`; `save_target` refuses to write, and the trainer
refuses to start a non-PASS identity.

## Required report fields

`excluded_rank_coverage`, `rank_scope_min`, `beta_nonzero_coverage_items`,
`displacement_norm_per_component`, `distinct_r_values`,
`distinct_t_beta_pairs`, `multi_edge_stratum_fraction`,
`multi_edge_stratum_edge_fraction`, `single_edge_stratum_items`,
`single_edge_stratum_item_coverage`, `orth_triangle_pearson`, and
`raw_edge_degree_spearman` are emitted in `TARGET_IDENTITY.json`.

## Test obligations

- 8-graph `F` truth table.
- Residual equals the triangle deviation within a degree stratum.
- Same-stratum constant graph has zero residual and zero-gate Phase1.
- `H_t` symmetric PSD, `H_t 1 = 1`, zero-mode preserved; `beta=0` bitwise.
- Unorthogonalized control has `|rho| > 0.3`; the normal target passes `<= 0.3`.
- Clean checkout: the target is not self-contained. Its base inputs
  `assets/behavior_graph_2018/forward.npz` and
  `results/research/issue956/graphrecip_k64_base_coords.npz` are host-local and
  untracked. On a clean checkout the target tests skip with the missing
  filenames; on the host they rebuild in `tmp_path` and compare SHA/digest.
