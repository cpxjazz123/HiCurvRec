# MotifGraphSID v56 Diagnostic Report - q1 vs q2+q3 Angular Readout Decomposition

## Scope and leakage boundary

- Diagnostic-only round; no formal Stage2/Stage3 training.
- Inputs: frozen target `motifgraphsid_target_v53_hyperbolic.npz` (sha256
  `4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574`, digest
  `e4479b62f527234f6ea7000043aa6cdb1e354ba60c4c03374d929884ea2538e4`), saved v41/v54/v55
  RQ-VAE and readout-head checkpoints, exported SIDs, and
  `results/stage0_build_parquet_2018/valid.parquet` (`sha256=c6d90d58...`, 24,772 rows,
  156,609 transitions, 9,913 supported items, 9,885 common valid-supported items).
- `test.parquet` is never read; training-fusion events are not used for the independent reference.
- Output: `V56_DIAGNOSTIC_ANGULAR_OBJECTIVES.json`
  (`sha256=73836bc7c9bef5050ed96dfe5867f7649f1f473443a63c011b86b76464faaa41`).

## Angular decomposition (target-valid rows)

| metric | v41 (Huber only) | v54 (residual unit-shell) | v55 (full unit-shell) |
|---|---:|---:|---:|
| full Huber | 0.008457 | 0.009918 | 0.011641 |
| cos(p_full, t) | 0.6639 | 0.5943 | 0.6019 |
| cos(p1, t) | 0.5766 | 0.4889 | 0.5372 |
| cos(p_res, t_res) | 0.3863 | **0.4436** | 0.2739 |
| cos(p_res_perp, t_res_perp) | 0.3794 | 0.4275 | 0.3223 |
| residual unit Lorentz distance | 1.2093 | **1.1490** | 1.2974 |
| orthogonalized residual unit Lorentz | 1.2150 | 1.1642 | 1.2619 |
| pred residual norm mean | 0.2575 | 0.1469 | 0.4255 |
| target residual norm mean | 0.7776 | 0.8349 | 0.8403 |
| target residual projection fraction on p1 | 0.1357 | 0.1712 | 0.2899 |
| pred residual projection fraction on p1 | 0.2066 | 0.2137 | 0.2540 |
| head effective rank | **16.509** | 21.041 | 21.664 |
| L1 distinct / L2 prefixes / L3 triples | 138 / 6568 / 9590 | 55 / 3536 / 9263 | 107 / 6193 / 9588 |

## Independent validation multi-scale reference hierarchy

| level | v41 groups / pair_frac / edge_capture@10 / enrichment@10 | v54 | v55 |
|---|---:|---:|---:|
| L1 | 138 / .01255 / .08971 / **7.149** | 55 / .04216 / .18777 / 4.453 | 107 / .01537 / .11273 / **7.336** |
| L2 | 6545 / .000263 / .004330 / 16.466 | 3528 / .000800 / .011037 / 13.802 | 6177 / .000314 / .006960 / 22.178 |
| L3 | 9553 / .0000155 / .0002833 / 18.280 | 9230 / .0000245 / .0006474 / **26.401** | 9554 / .0000136 / .0002428 / 17.836 |

Nested lift@10: v41 L1->L2 `2.303`, L2->L3 `1.110`; v54 `3.099`, `1.913`; v55 `3.023`, **`0.804`**.

Findings:

1. v54 has the best residual **angular** geometry (`cos(p_res,t_res)=0.4436`, residual unit Lorentz
   `1.1490` best, orthogonalized `1.1642` best) and the strongest nested refinement lifts
   (`3.099`/`1.913`, L3 enrichment `26.401`), but its residual supervision corrupts the shared readout
   spectrum (`head effective rank 16.51 -> 21.04`) and target-to-p1 margin (`cos(p1,t)` 0.577 ->
   0.489), collapsing L1 distinct `138 -> 55` and lowering L1/L2 enrichment to `4.45/13.80`.
2. v55 restores L1/L2 separability (`distinct 107/6193`, L1/L2 enrichment `7.34/22.18`), but destroys
   residual angular alignment (`cos(p_res,t_res)=0.2739`) and breaks L2->L3 nesting (`lift=0.804`),
   with the largest p1-projection leakage (`target residual proj 0.290`) and largest readout-head
   eff-rank drift (`21.66`).
3. Orthogonalizing `t_res`/`p_res` against `p1` does not by itself fix v54's L1 coarsening: the
   orthogonalized cosine drops from `0.4436` to `0.4275` (still better than v41/v55), while the shared
   `head.weight` receives both primary and residual gradients. The next single axis to test is therefore
   **detaching `head.weight` (and preserving v41 primary-Huber head spectrum) inside the residual
   unit-shell loss** so residual gradient updates only residual quantization levels 2+3 while the
   shared readout directions/head stay governed by v41's exact full-readout Huber; this targets
   v54's L1 collapse without abandoning its best residual angular geometry.

## Stage4 MCP comparison (v55 vs v3, invoked this round)

- Bundle: `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_v55_hyperbolic_rq/TIGER_2018_motifgraphsid_v3_rq/4e829b73bb92_5ac79efa7647/collect.json`.
- validation paired top10: `1485` vs `806`, delta `+2.745pp`, McNemar `p=2.019e-121`, bootstrap 95% CI
  `[2.503, 2.964]pp`, discordant `806/127`.
- SID: candidate L1 distinct `107`/collision `0.989216`, L2 collision `0.375831`, L3 collision
  `0.033663` vs baseline L1 `46`/`0.995364`, L2 `0.569039`, L3 `0.044346`; migration same_fraction L1
  `0.006652`, L2/L3 `0`; target overlap@10 `0.4694`, effective rank `24.60` vs `25.31`.
