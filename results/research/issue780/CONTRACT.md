# Issue #780 contract — K_geo v10 lookup-free analytic kernel on graphwedge (no training)

**INFRA_MODE = FROZEN.** The issue authorizes white-box diagnosis, mechanism implementation and
unit/DDP checks only: **no Stage2, no SID export/admission, no Stage3, no Stage4.**

## Scope

- Diagnosis target: `#778` `graphwedge` K_geo v9 = `2,415/24,772` (`R@10 0.097489`) vs `#751` v5 =
  `2,541`, same graph, same #572 calibration, same stable SVD, same Stage3 protocol.
- Copy origin: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq` (file-by-file).
- Candidate: `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v10_rq`.
- `model/*.py` byte-identical to the copy origin (checked in `PROVENANCE.json` and a unit test).
- Stable SVD kept from #751: `zero_diag.py` (explicit diagonal zeroing) + canonicalising
  `graphcoord.truncated_svd` (relative-gap groups `< 0.01`, projection `1 + 0.5 sin(2πi/n)`,
  truncation margin `max(rank+8, 2·rank)`).

## Kernel formula (pure analytic, no lookup table)

Per motif edge, with block distances `d_k` from the frozen #572 manifold blocks
(`curvdiff_mixed.block_distance`), block medians `σ_k`, calibration curvatures `c_k`:

```
r_k      = (d_k / σ_k)^2
D_full   = sqrt(Σ_k d_k^2)
s_abs    = 1 - (D_full / q25(D_full))^2          # joint geodesic scale (v5 form)
s_global = 1 - mean_k r_k                        # v9 global term
w_k      = c_k / Σ_j |c_j|
s_block  = Σ_k w_k (1 - r_k)                     # v9 signed-curvature term
z        = 2.0·s_abs + 0.5·s_global + 1.0·s_block
m(z)     = P - (P+Q)·sigmoid(-(z - z0)/τ),  z0 = τ·ln(P/Q)
K        = exp(g·m(z))
```

Constants: `ABS_WEIGHT=2.0`, `NORM_WEIGHT=0.5`, `BLOCK_WEIGHT=1.0`, `P=0.5`, `Q=4.0`, `τ=3.0`,
`g = 0.40509366` from `results/research/issue572/curvdiff_stats.json` (`zero_curvature` gain
reference), curvatures `[-0.31871453, 0.62221783, 0.66094804, 0.64508623]` from
`results/research/issue572/motif_wedge_curvdiff_coords.npz`. No fitting, no lookup `.npz`, no
motif branch in the kernel, no binary `negative_mass` switch, no orthogonal `+1` head.

Amplitude map properties: `m(0)=0` exactly (`sigmoid(ln(P/Q)) = P/(P+Q)`), monotone increasing,
`m→+P` as `z→+∞`, `m→−Q` as `z→−∞`, so the kernel is bounded in
`(exp(-gQ), exp(gP)) = (0.1979, 1.2245)`; with the frozen gain the gain-1 floor/ceiling are
`exp(-1.6204) = 0.1979` and `exp(0.2025) = 1.2245`. The negative side saturates slowly
(`τ=3`), so high-curvature mixed graphs reach `~0.2–0.3` for far wedges, while the positive
side stays mild (`P=0.5`).

## Why this acts on the v9 root cause

`DIAGNOSIS.md` / `DIAGNOSIS_V9_VS_V5.json` show that v9 (a) dropped the joint `D_full` term, so
51,840 far Block-0 wedges (`d0 ≥ 8`) kept mean `K=1.0077` instead of v5's `0.2522`, and (b) the
symmetric `exp(g·tanh z)` floor `exp(−g)=0.667` cannot damp at all (0% of edges reach it). v10
restores `2.0·s_abs` and replaces the tanh range with the bounded asymmetric logistic above.

## Acceptance mapping (implementation-only issue)

| id | requirement | evidence |
|---|---|---|
| C1 | diagnosis report; baseline Git SHA, copy manifest, per-file SHA-256, mechanism diff, frozen input SHA; `model/*.py` zero diff; canonical `target_identity.json` keys (`path`/`sha256`/`content_digest`) | `DIAGNOSIS_V9_VS_V5.json`, `PROVENANCE.json`, tree `target_identity.json` |
| C2 | analytic formula document (no lookup); pure-manifold `c`; strict zero-curvature `K≡1`; positive/bounded; kernel distribution confirms released far-edge damping floor | `CONTRACT.md` (this file), `V10_COMPARISON.json`, real target identity |
| C3 | zero-curvature bit equality, `±1e-6` continuity, all-positive/mixed signs, entry self-loops, same-degree topology control, `curvdiff` gradcheck non-zero, zero-weight equivalence, stable-SVD perturbation, real `world_size=4` DDP smoke | `PYTEST.log`, `DDP_SMOKE.log` |
| C4 | no Stage2 / SID / Stage3 / Stage4 | filesystem check |

## Failure semantics

Implementation/numeric defect → repair inside the tree, rerun only the affected tests. A passing
write-up without executed test evidence is not completion.
