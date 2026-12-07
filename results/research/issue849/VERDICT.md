# Issue #849 VERDICT — K_geo v24 (1/5): negative Pareto result, no v24 candidate

**C1 satisfied · C2 not applicable (no candidate created) · C3 satisfied · no training run.**

- No legal operator variant dominates v23 across the five motifs.
  - **β (SECOND_ORDER)**: β=0.75/1.0 raise L1 η² on 4/5 motifs but degrade ffl
    (0.1294→0.1251/0.1234); ffl prefers β=0.25 (0.1451), m3 0.75, wedge/recip 1.0 — conflicting optima.
    β=0.75/1.0 displace m3 by 0.245/0.248 and recip by 0.862/0.893.
  - **Normalization**: row/one-sided drop η² by 30–83% on wedge/m4/m3/recip (Procrustes 1.10–1.36);
    ffl's one-sided base is already best (sym variant: η² 0.1294→0.1163, acc 0.164→0.047).
  - **Whitening**: exact algebraic identity (per-column scaling cancels in `standardize`); Procrustes ≤2.7e-14.
- **The L1-separability proxy does not predict the Stage3 L1 first-loss**: pearson(η², L1 first) = −0.42,
  pearson(margin, L1 first) = +0.50 (wrong sign), pearson(l1_hard_er, L1 first) = −0.37; recip has the
  highest η² (0.379) yet the 2nd-worst L1 first-loss (12,681).
- L1 first-loss is motif-invariant (12,292–13,600, spread 10.6%) while hits span 2,289–2,497;
  pearson(L1 first, hits) = −0.628.
- Metric floor: accuracy ±0.005, margin ±0.01 (tie flips; a 1e-8 coordinate change moves recip's
  accuracy by 0.005); **only η² is stable**, so the decision uses η² + Procrustes.
- m3 provenance: the tree builder reproduces its frozen target exactly (1.9e-15); a CSR round-trip
  re-orders storage and the SciPy `setdiag` quirk is order-sensitive (7,832 entries, max 0.392),
  so m3 deltas use its own rebuild base (frozen 0.1862/0.0842 vs rebuild 0.1857/0.0788).

**v23 remains the Pareto frontier of the legal mechanism space; no v24 tree, no Stage2/3/4 run.**
