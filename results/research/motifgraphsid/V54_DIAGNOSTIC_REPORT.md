# MotifGraphSID v54 Diagnostic Report - Residual Readout Geometry and v53 Target/Reference Hierarchy

## Scope and independent-leakage boundary

- Diagnostic-only analysis before the v54 mechanism candidate; no formal training this diagnostic step.
- Inputs: frozen target `motifgraphsid_target_v53_hyperbolic.npz` (byte-identical to v41/v50/v51;
  sha256 `4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574`, digest
  `e4479b62f527234f6ea7000043aa6cdb1e354ba60c4c03374d929884ea2538e4`), saved v41/v53 RQ-VAE and
  head checkpoints, exported SIDs, and `results/stage0_build_parquet_2018/valid.parquet`
  (`sha256=c6d90d58435f0eac148ce88588de80557becaa8c6413859a67eed0a7c7d7180d`).
- `test.parquet` is never read; training-fusion events are not used for the independent reference.
- Reference groups use only validation next-item transitions (24,772 rows, 156,609 transitions,
  9,913 supported items; 9,885 common valid-supported items). Target-neighbor vs reference top-10
  overlap is low (`0.0185`), consistent with v46/v49; target and reference are not recycled.
- Machine-readable output: `V54_DIAGNOSTIC_RESIDUAL_GEOMETRY.json`
  (`sha256=5396dd155489ce377af025b2134c20606d191ffea7b1fec9ba9e6b6ef8b9bffc`).

## Core residual geometry comparison (v41 vs v53)

| metric | v41 | v53 | change |
|---|---:|---:|---:|
| full Huber | 0.008457 | 0.008459 | +0.000003 |
| residual Huber | 0.008457 | 0.008459 | +0.000003 |
| predicted residual norm mean | 0.2575 | 0.2801 | +0.0226 (+8.8%) |
| target residual norm mean | 0.7776 | 0.7960 | +0.0184 |
| residual norm ratio `||p_res||/||t_res||` | 0.331 | 0.352 | +0.021 |
| cosine(`p_res`, `t_res`) | 0.3863 | 0.4235 | +0.0373 |
| **unnormalized residual c=1 Lorentz distance** | **0.7217** | **0.7257** | **+0.0040 (worse)** |
| cosine(`p`, `t`) | 0.6639 | 0.6668 | +0.0030 |
| cosine(`p1`, `t`) | 0.5766 | 0.5553 | -0.0213 |
| L1 codebook used / max bucket | 138 / 342 | 100 / 449 | coarsened |
| L2 distinct prefixes / L3 distinct triples | 6568 / 9590 | 5907 / 9534 | fewer |
| k=10 `cos(p_res_i, mean neighbor t_res)` | 0.2642 | 0.3108 | +0.0466 |
| k=10 `cos(p_res_i, p_res_j)` for target-neighbor pairs | 0.1519 | 0.1985 | +0.0466 |
| k=10 target-neighbor residual alignment `cos(t_res_i, mean neighbor t_res)` | 0.8010 | 0.8095 | +0.0086 |

Findings:

1. v53's residual loss improved residual **angular** alignment (`cos(p_res,t_res)` 0.386 -> 0.424)
   and target-neighbor residual consistency, and shifted L1 to fewer groups (138 -> 100) with higher
   L1 positive hit rate (`0.1529` vs v41 `0.1302`; Stage3 L1 hits `17299` vs `16048`, L1 first-loss
   `7473` vs `8724`).
2. However its unnormalized Lorentz residual distance **worsened** (0.7217 -> 0.7257) because the
   predicted residual norm (`0.258 -> 0.280`) is far below target residual norm (`0.778 -> 0.796`);
   the radial term dominates and perturbs head scale/spectrum (`head bias norm 0.1513 -> 0.1737`,
   effective rank `16.51 -> 16.01`), collapsing L1 groups and leaving Stage3 `R@10` at `0.102293`
   (below v3 `0.104109`, v38 `0.104796`, v41 `0.106168`), NDCG@10 `0.075993` (below v41 `0.077928`
   and v38 `0.078136`).
3. The original v54 neighborhood-consistency proposal is therefore not the right next axis: v53
   already increased residual neighbor consistency (`k=10 cos_pres_rbar 0.264 -> 0.311`,
   `neighbor-pair cos 0.152 -> 0.199`) and `cos(t_res_i, neighbor_mean t_res)=0.80`, so an unnormalized
   neighbor pull would deepen the radial/norm distortion already responsible for L1 collapse. The
   single-axis hypothesis becomes **unit-shell angular residual hyperbolic loss**: keep v41's exact
   Huber full-readout supervision, normalize both `p_res` and `t_res` to the unit tangent sphere before
   computing the c=1 Lorentz tangent-chart distance (removing radial scale confounding), and preserve
   the q1 stop-gradient boundary.

## Independent validation multi-scale reference hierarchy (valid.parquet only)

| level | v41 groups / pair_frac / edge_capture@10 / enrichment@10 | v53 groups / pair_frac / edge_capture@10 / enrichment@10 |
|---|---|---|
| L1 | 138 / .012549 / .08971 / 7.149 | 100 / .016952 / .11720 / 6.914 |
| L2 | 6545 / .000263 / .004330 / 16.466 | 5888 / .000315 / .005038 / 16.016 |
| L3 | 9553 / .0000155 / .0002833 / 18.280 | 9497 / .0000181 / .0003338 / 18.470 |

Nested lift@10: v41 L1->L2 `2.303`, L2->L3 `1.110`; v53 L1->L2 `2.317`, L2->L3 `1.153`.
Both preserve nested multi-scale reference enrichment; v53's coarser L1 raises raw edge capture but
lowers L1 enrichment (`7.149 -> 6.914`) and L2 enrichment (`16.466 -> 16.016`), consistent with L1
semantic coarsening rather than improved branch preservation. Next mechanism should therefore keep
v41's full Huber L1 partition and apply hyperbolic geometry in a scale-invariant angular residual
readout (v54), not another global radial/teacher change.
