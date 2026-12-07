# Issue #810 diagnosis: v17 Gaussian regime weight and gated `s_global` on graphrecip

Baseline HEAD `b98f454123`; candidate tree `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v17_rq`, copied from
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq` (14 identical files, `graphcoord.py` and `train_rqvae.py`
modified, 6 added files; `model/*.py` 4/4 byte-identical). Target
`results/research/issue810/graphrecip_geokernel_v17_coords.npz`, sha256 `87ebc61b76fffb5551e061a99a26367803ef1448c36caca4aa5022c9f3458af8`,
digest `c5def6a105a49fa02c91753ab09c5a2d0274299b16e905cdc8405625e25ccd62`, 2,052 valid nodes.

## Frozen inputs (all contract checks PASS)

| input | sha256 |
|---|---|
| `results/stage0_build_parquet_2018/train.parquet` | `813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790` |
| `assets/behavior_graph_2018/item_ids.npy` | `d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d` |
| `assets/behavior_graph_2018/metadata.json` | `7b6ccc7f6d78498aad8a269cddfd0b47bcd3467ffd9b211167c4352012c08fa2` |
| `assets/behavior_graph_2018/forward.npz` | `775f99b72897e3b3045d81b31fc0432f5e936da2aec3b1eb67524ba6267ba0fc` |
| `results/research/issue729/motif_recip_mixed_coords.npz` | `901f4a83b759075e5d3d4e03dfd20d2b7292e23cadc6d69f859eec600d970c2e` |

## White-box: the two residual v16 defects

v16 (`#809`, 2,234 hits) used the v14 regime weight `alpha = rho·exp(1-rho)` and the constant `s_global` weight 0.5.
At the frozen graphrecip calibration `rho = 5.247812`:

| quantity | v16 | v17 |
|---|---|---|
| `alpha` (wedge envelope leak) | `0.075020` (7.5% damping) | `7.65e-8` |
| `norm_weight` (unsigned dilution) | `0.5` | `7.29e-9` |
| score at graphrecip | `0.5·s_global + s_local` | `s_local` |
| kernel min/max | `0.5940 / 1.5692` | `0.6264 / 1.5972` |
| kernel mean | `1.0570` | `1.1069` |
| enhanced share | `46.42%` | `49.44%` |

The leak is removed analytically: `rho·exp(-(rho-1)^2)` is 0 at `rho=0`, 1 at `rho=1`, and `7.65e-8` at
`rho=5.248`; the norm weight is gated by the same `1-gate(ρ)` term as `s_abs`.

## Selection of the gated norm weight (control rejected)

On graphrecip the constant-0.5 control is bit-equivalent to the v9 kernel: field Pearson `1.0000` (Spearman
`1.0000`), target Procrustes vs v9 `2.15e-8`, vs v16 `0.00748`. That control only re-creates the diluted v9
mechanism, so v17 uses the gated weight (pure contrast, the #729 structure).

## Reciprocal target comparison (2,052 shared valid nodes)

| comparison | field Pearson | field Spearman | target Procrustes |
|---|---|---|---|
| v17 vs v9 | 0.9744 | 0.9647 | 0.8193 |
| v17 vs v16 | 0.9737 | 0.9647 | 0.8195 |
| v17 vs v15 | — | — | 0.4858 |
| v17 vs #729 | 0.8890 | 0.8820 | **0.3397** |

v17 is the closest of the compared K_geo targets to the #729 `unifiedcurv` target while remaining a materially new
target vs v16/v9 (Procrustes > 0.3). Kernel distribution vs the #729 identity: v17 `[0.6264, 1.5972]`, mean
`1.1069`, enhanced `49.44%`; #729 `[0.6102, 1.6386]`, mean `1.0640`, enhanced `48.71%`; the gated norm raises the
far-edge damping floor from v9's `0.6261` and removes the unsigned dilution.

## Reference-motif fidelity (v17 must keep the v11/v13 kernels)

| motif | rho | alpha | gate | abs / norm / lw | kernel min/max | field Pearson/Spearman | Procrustes vs reference |
|---|---|---|---|---|---|---|---|
| graphwedge | 1.000000 | 1.0 | 0 | 2.0 / 0.5 / 0.2 | 0.1606 / 1.1606 | 1.0000 / 1.0000 | 0.0435 (v11) |
| graphm3 | 0.000000 | 0.0 | 0 | 2.0 / 0.5 / 0.2 | 0.6976 / 1.1694 | 0.9999 / 1.0000 | 0.0081 (v13) |
| graphm4 | 0.000000 | 0.0 | 0 | 2.0 / 0.5 / 0.2 | 0.7914 / 1.1916 | 0.9931 / 0.9987 | 0.0425 (v11) |

All three are inside the `< 0.05` fidelity bound and use the same v16 formula (the Gaussian alpha is exactly equal to
the old alpha at `rho=0,1`; the gated norm equals 0.5 at gate 0).

## Invariants

- Zero curvature: `K ≡ 1` bitwise (`kernel_value` returns `np.ones`; end-to-end target equals the frozen graphrecip
  builder for `c=0, g=0`).
- Continuity: `+1e-6 → -1e-6` curvature perturbation changes `K` by `< 1e-5`; `g → 0` is bounded by the envelope.
- Bounded, positive, finite; symmetric mirrored `(out-out.T).nnz == 0`; self-loops removed; CSR entry order preserved.
- No lookup, no interpolation, no motif branch, no `K_-·K_+`, no `+1` head: `grep` for `np.interp`, `spline`,
  `amplitude_map.npz`, `motif ==` returns nothing.
