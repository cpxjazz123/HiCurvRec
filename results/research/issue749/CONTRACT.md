# Issue #749 contract — K_geo v4

- Start `graphcoord/TIGER_2018_graphwedge_rq`; candidate `TIGER_2018_graphwedge_geokernel_v4_rq`; `model/*.py` byte-identical.
- Diagnostic finding: v3 has Spearman `0.999825` vs #579 but its middle quantiles are shifted upward: v3 Q25/Q50/Q75 = `0.351/0.614/1.007` vs #579 `0.453/0.743/0.899`; enhanced share `25.34%` vs `7.29%`. Target-build `zero_diag.py` and `graphcoord.py` hashes are identical between the candidate lineage and #579.
- Rank layer: v3 score `S=2(1−(D/q25(D))²)+0.5(1−mean r²)+0.2Σw(1−r²)`.
- Amplitude layer: fixed 257-knot monotone quantile map `M(S)` fitted to `log(K_579)/g`; `K=exp(g·M(S))`. This is one scalar map, not a product of two kernels.
- Kernel now matches #579 marginal: min/max/mean `0.160643/1.227049/0.671899`, enhanced `7.2943%`, Spearman `0.999825`, max abs edge diff `0.04076`.
- Target `7faf4c3e…`; 9,913 valid.
- Stage2 four ranks/1000; Stage3 clean MCP 1024/rank global 4096, 150 epochs, beam 20; threshold `>2,479`, target 2,610.
