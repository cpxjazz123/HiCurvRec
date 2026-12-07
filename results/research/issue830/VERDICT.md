# Issue #830 VERDICT

**NO_LEGAL_IMPROVEMENT.** v21 = v20 formula on the wedge (`w=0`, `alpha=1`, affine envelope) is the legal frontier:
- v21 vs #579 Procrustes **0.50695**; v11 vs #579 **0.50713**; v21 vs v11 **0.04347**.
- Effective ranks 27.083/27.098/27.065; kernel min/mean identical to 1e-4; the gap is edge-level assignment.
- Every tested legal variant (signed/abs, amplitude product/blend/sum/tanh, score w=0.25..1) increases the #579 distance.
- The #579 gain sits entirely in L3 (L3|L2 0.7057 vs 0.6925) and comes from the forbidden `K_- * K_+` double kernel.
- Five-motif fidelity: v21 changes no constant; m3/m4/ffl (`alpha=0`) and recip (`alpha=7.6e-8`) reproduce the v20 targets exactly (residual 0.0 < 0.05).

The 41-hit #579 gap cannot be closed under the #815/#830 constraints; the issue's fallback quantitative evidence is
`DIAGNOSIS.md`/`DIAGNOSIS.json`, and the v21 tree/target are the legal frontier for the next white-box audit.
