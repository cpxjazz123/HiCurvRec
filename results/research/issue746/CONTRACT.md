# Issue #746 contract — K_geo v3

- Start `graphcoord/TIGER_2018_graphwedge_rq`; candidate `TIGER_2018_graphwedge_geokernel_v3_rq`; `model/*.py` byte-identical.
- Edge attribution: Pearson `0.705636`, Spearman `0.694429` for K_v2 vs #579. #579 decays 3,402 edges that v2 enhances; those edges have Block-0 |d| median `8.2075` vs Blocks 1–3 `0.4080`. The missing signal is absolute joint distance, not just marginal range.
- v3 features: `u=(D_full/q25(D_full))²`, `S_abs=1-u`; `S_norm=1-mean(r_k²)`; `S_local=Σw_k(1-r_k²)`.
- `z=2·S_abs+0.5·S_norm+0.2·S_local`; rational non-saturating map `f(z)=z/(1+z/0.5)` for `z≥0`, `f(z)=z/(1−z/4.5)` for `z<0`; `K=exp(g·f(z))`.
- Bounds `[exp(−4.5g), exp(0.5g)] = [0.1616,1.2247]` at `g=0.40509366`, matching #579's `[0.1606,1.2270]`.
- Target `140c364a…`; 9,913 valid; kernel `0.239461–1.183136`, mean `0.664268`, enhanced `25.34%` / damped `74.66%`.
- Stage2 four ranks/1000; Stage3 must use clean MCP 4-GPU, 150 epochs, beam 20; threshold `>2,479`, target 2,610.
