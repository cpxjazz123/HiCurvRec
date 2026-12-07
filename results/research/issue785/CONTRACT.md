# Issue #785 contract — K_geo v11 (lookup-free analytic tail + zero-curvature continuity), no training

**INFRA_MODE = FROZEN.** Only diagnosis, implementation, unit tests and a 4-rank DDP smoke.
No Stage2 training, no SID export/admission, no Stage3, no Stage4, no R2 upload.

## Locked inputs

| item | value |
|---|---|
| lineage | `#780` v10 tree → `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v11_rq` |
| calibration | `results/research/issue572/motif_wedge_curvdiff_coords.npz` (sha `28750276…`), `curvdiff_stats.json` (sha `c4ee4281…`), gain `0.40509366` |
| reference kernels | v5 `#751` (lookup map, `amplitude_map.npz`), v10 `#784` (analytic logistic, mean 0.753, enhanced 22.08%) |
| frozen data | `results/stage0_build_parquet_2018/`, graph `results/research/behavior_graph/`, 230,728 wedge edges |

## Diagnosis (pre-implementation)

`results/research/issue785/diagnose.py` (read-only) recomputes on the frozen calibration:

- v5 score composition `z = 2.0·s_abs + 0.5·s_global + 0.2·Σ(|c_k|/Σ|c|)(1−r_k)` (unsigned block
  weights) versus v10's `1.0·Σ(c_k/Σ|c|)(1−r_k)` (signed) — correlation with the frozen transfer
  `y = ln K_v5 / g`: v5 score `0.99979` Pearson / `1.0` Spearman; v10 score `0.99756` / `0.99248`.
  The signed 1.0 composition is the source of v10's `65.9%` >10% divergence and `14.8%` sign
  disagreement.
- v10's amplitude map forces `m(0)=0` and has `τ=3.0`; the calibrated transfer has
  `y ∈ [−4.514, 0.505]`, median `−0.735`, neutral crossing at the `92.7` percentile. A bounded
  logistic with a free centre reproduces the transfer; the fit is one deterministic least-squares
  call (no seed, no search), recorded in `FIT.json`.

## v11 mechanism

```
r_k      = (d_k/σ_k)^2;  D_full = sqrt(Σ d_k^2)
s_abs    = 1 − (D_full/q25(D_full))^2
s_global = 1 − mean_k r_k
s_local  = Σ_k w_k (1 − r_k),  w_k = |c_k| / Σ_j |c_j|        (unsigned, v5 composition)
z        = 2.0·s_abs + 0.5·s_global + 0.2·s_local
m(z)     = L + (H − L) / (1 + exp(−(z − c)/w))                 (monotone, bounded)
g_eff    = g · clip(‖c‖ / ‖c_ref‖, 0, 1)                       (continuous curvature gain)
K        = exp(g_eff · m(z))
```

- `L=−4.94, H=0.505, c, w` come from the quantile-anchored fit in `FIT.json`; `‖c_ref‖` is the
  frozen calibration norm, so `g_eff = g` exactly on the calibration.
- The gain produces continuity at `c → 0` for any path: `g_eff → 0` ⇒ `K → 1`, with `K ≡ 1`
  exactly at `Σ|c| = 0` or `g = 0`, and `build_target` short-circuits to `GW.build_arrays`
  bit-identically in that case.
- Bounded: `K ∈ (exp(g·L), exp(g·H)) = (0.135, 1.227)`; no lookup table, no motif branch, no
  `K₋·K₊` rewrite, no `+1` orthogonal head.

## Acceptance mapping

| id | requirement | evidence |
|---|---|---|
| C1 | diagnosis report: z composition, map inflection/slope, quantile targets (`enhanced 7–10%`, `q50 0.72–0.76`, `mean 0.65–0.69`), >10% diff, sign agreement, Procrustes and spectrum | `FIT.json`, `diagnose.py`, `DIAGNOSIS.md` |
| C2 | v11 tree, module, wiring, `model/*.py` parity | tree + `PROVENANCE.json` |
| C3 | `K>0`, zero-diagonal symmetry, `c=0/gain=0 ⇒ K≡1`, continuity, no lookup, Procrustes < 0.385 | `build_target.log`, `pytest`, Procrustes in `TARGET_COMPARE.json` |
| C4 | full pytest + `world_size=4` DDP smoke | `PYTEST.log`, `DDP_SMOKE.log` |
| C5 | diagnosis/audit written to `results/research/issue785/`, issue closed; no training | no `_runs/*v11*`, no stage3 v11 dir |

## Model-file parity note

The issue's literal path `stage2_RQ-VAE/baseline/model/*.py` does not exist: the baseline container
holds three trees whose `model/` files differ. The graph-coordinate lineage used by every K_geo
arm is `baseline/TIGER_2018_graphcoord_rq`, whose model is byte-identical to v10's; `v11` keeps it
unchanged and a test pins equality against both. `baseline/TIGER_2018_beh_rq` differs in
`model/layers.py` (no `KMeans(random_state=42)`) and `model/model.py` (no `return_quantized`),
which the frozen Stage2 recipe and the coordinate readout require, so it cannot be the parity
target.

## Failure semantics

Numeric defect → repair in the tree and rerun only the affected tests. Target distribution outside
the issue's bands → adjust the *derivation* (anchors/composition), never hand-tune constants to a
recall number (no training happens here).
