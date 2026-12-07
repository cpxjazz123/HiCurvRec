# Issue #823 contract (Part 1: diagnosis + mechanism; training forbidden)

Arm: `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v19_rq`.
Baseline HEAD: recorded in `PROVENANCE.json`.
Issue body sha256: `b2560127d8d1031a2b6dc3a393cafdc6fb3a944ad78e04ebb1c1ae14f2863596`.
Infra mode: **FROZEN** — mechanism, target and tests only; no Stage2/3/4/R2.

## Mechanism change (v18 → v19)

The v18 balanced branch uses a symmetric amplitude map
`f_bal = cap·u/(cap+|u|)` with `cap = WEDGE_GAIN_REF/g`, so both tails saturate at
`±WEDGE_GAIN_REF` in log-amplitude. At the FFL gain `g = 0.19803` this pushes the damped
tail to `K_min = 0.687285` (v9 tanh: `0.820345`), and the #822 run lost 131 hits vs v9
with the weakest `L2|L1 = 0.3107`.

v19 keeps everything of v18 except the negative side of the balanced branch:

- positive side: `f_pos = cap·u/(cap+|u|)` (unchanged, `cap = WEDGE_GAIN_REF/g`)
- negative side: `f_neg = −cap_neg·|u|/(cap_neg+|u|)` with the **parameter-free**
  `cap_neg = sqrt(cap)` (no fitted constant, no motif branch, no lookup)
- `u = (z − q50(z)) / robust_scale(z−q50)`, `z = 2(1−gate)s_abs + 0.5 s_global + (0.2+0.8·gate)s_local`
- gate/tanh and asymmetric-envelope terms unchanged, so the mixed-sign reciprocal branch
  (`gate≈1, alpha≈0`) and the wedge branch (`alpha=1`) are untouched.

Rationale: the square-root limit reduces the negative saturation depth
`g·sqrt(cap) = sqrt(g·WEDGE_GAIN_REF)` continuously with the curvature gain, and leaves
the mid-range map nearly unchanged, which is what the frozen reference targets constrain.

## Falsifiable predictions (measured in `DIAGNOSIS.md`)

| motif | prediction |
|---|---|
| graphffl | `K_min > 0.80`; Procrustes vs #774 v9 materially below v18's `0.058336`; K_min deviation vs v9 `< 0.02` |
| graphwedge | Procrustes vs v11 #786 `< 0.05` (alpha=1 branch unchanged) |
| graphm4 | Procrustes vs v11 #788 `< 0.05` |
| graphm3 | Procrustes vs v13 #797 `< 0.05` |
| graphrecip | Procrustes vs v18 #818 `< 0.05` (gate/tanh branch unchanged) |
| zero curvature / zero gain | `K ≡ 1` exact and bitwise `GF.build_arrays` |
| `c→0`, `g→0+` | continuous to 1 |
| directed invariants | `K>0`, self-loops removed, stored CSR order, asymmetry kept |

## Acceptance checklist

| # | requirement |
|---|---|
| C1 | `DIAGNOSIS.md`: v19 vs v18/#774 (ffl) and the four frozen references; kernel distributions, Pearson/Spearman, RANK=32 Procrustes |
| C2 | baseline SHA, copy manifest, per-file SHA-256, mechanism diff, `model/*.py` zero diff |
| C3 | target + identity + `target_identity.json`; full pytest incl. five-motif branchless consistency; world_size=4 DDP smoke; evidence in `results/research/issue823/`; close |
