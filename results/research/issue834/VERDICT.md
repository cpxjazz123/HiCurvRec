# Issue #834 VERDICT

**SUPPORTED: the signed local block weight is the sole cause of the v21 −103.** The negative
curvature block contributes `+0.14184` in v11 and `−0.14184` in v21, reordering the local score
(Spearman 0.578) while the diffusion spectrum (cos ≥ 0.999743) and 10-NN neighborhoods
(Jaccard 0.9175) stay almost unchanged. The RQ L1 boundary absorbs the perturbation: L1 codes
245→243, quant error 0.1276→0.1317, l1_hard_er 18.760→19.136, L1 first-loss +243 (12,191→12,434);
the deep levels improve (L2 −88, L3 −117, L3|L2 0.6925→0.7073), giving the net −103 hits.

**v22** replaces the sign rule with the manifold-gated blend
`w=(1-alpha)c/Σ|c| + alpha|c|/Σ|c|`. At the wedge (`alpha=1`) it reproduces the frozen v11 target
at Procrustes **2.24e-10** (max raw difference 2.3e-10); m3/m4/ffl are bitwise unchanged
(`alpha=0`), recip changes by at most `2.04e-8` in kernel weight (`alpha=7.65e-8`). No motif
branch, no lookup, no `K_- * K_+`; zero curvature is exactly `K≡1`. The #579 gap (0.507
Procrustes) is untouched and remains forbidden territory.

No Stage2/SID/Stage3/Stage4 training was started (Part 1, 禁训).
