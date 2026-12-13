# Issue #1142 - three-layer identifiability evidence

All numbers are copied from the frozen artifacts at commit `cfd833f74b`.
No number is recomputed from a new run.

## 1. Edge level: v57 standard augmented Forman

- Formula: `F=4-d_i-d_j+3T`; `Fhat=F/mean|F|`.
- Graph: 2,052 valid nodes, 3,578 edges.
- `|Spearman(Fhat, d_i+d_j)| = 0.966963` (`raw_edge_degree_spearman=-0.966963`).
- Per the pre-registered 0.9 gate, v57 stopped before Stage2/SID/Stage3.
- Degree-term variance `2000.846459`; triangle-term variance `346.762636`.
- Moved items `1,576/2,052 = 76.80%`.

**Reading:** at the edge level the raw Forman field is a degree surrogate, not a
triangle/curvature signal. This is a hard identifiability failure for v57.

## 2. Component level: v58 degree-orthogonalized Forman

- `F_orth = F - mean{F : (min d,max d) identical}`; `Fhat=F_orth/mean|F_orth|`.
- `rho(beta_C, mean component degree) = 0.681123`.
- `beta=0` on **218/235** components (`beta_nonzero_components=17`).
- `orth_triangle_pearson = 0.155759`.
- Target moved items `1,580/2,052 = 76.998%`; `moved_norm_mean=0.022943`.
- Target SHA `e49da2f5...`; digest `6b9dea94...`.

**Reading:** residualizing the degree term fixes the edge-level correlation
(`edge_degree_spearman=0.051259`) but the component gate still tracks degree
(`0.681`), and 218/235 components never activate. The component target remains
degree-structured.

## 3. L1 partition level: v59 curvature-weighted partition

- Reciprocal graph 2,052 nodes / 3,578 edges; `rho(cut, degree)=0.051238`.
- `eta=59.359652`.
- Curvature: cut reduction `0.558508`, reassigned `1,057/2,052 = 0.515107`.
- Global shuffle: cut `0.532488`, reassigned `0.509259`, moved-set Jaccard
  `0.763423`.
- Degree-matched shuffle: cut `0.489140`, reassigned `0.515107`, moved-set
  Jaccard `0.859279`.
- Advantage over the best control: `0.026020`.
- Moved mean incident `Fhat=-0.030727`; active mean `0.0`.
- `active_fhat_q75=0.0`; moved `>=0` share `0.696310`.
- Per the pre-registered gate, `reassigned > 0.10` and degree-matched
  `Jaccard > 0.8` both fail: **UNSTABLE**; no training.

**Reading:** the cut reduction is real but largely reproduced by non-curvature
reweightings. The curvature-specific arrangement is not separated from a
degree-matched null by the pre-registered criteria.

## Cross-layer conclusion

The three layers fail in different ways:

| layer | failure mode | evidence |
|---|---|---|
| edge | degree-dominated curvature | `|rho|=0.966963` |
| component | beta still degree-correlated; mass zero gate | `rho=0.681123`; `218/235` zero |
| L1 partition | reassignment and control overlap | `51.51%`; `Jaccard 0.859279` |

This is evidence that the **tested pipeline** did not demonstrate an
identifiable curvature-specific L1 signal. It is **not** a proof that no such
signal exists: v59 has the M1/M2 protocol/proxy defects documented separately.
