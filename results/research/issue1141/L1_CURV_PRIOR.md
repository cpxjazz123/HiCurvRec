# Issue #1141 L1 curvature partition diagnostic

Protocol `d597e1e2072dbabdb248c56f89435f5d07b427fbe36db915aa6085cd4b9e2539`; audit only, no training.

- graph edges `3578`, nodes `2052`; rho(cut, degree) `0.051238`; clip `0.029067`.
- eta `59.359652`; active items `2052`; base L1 unique `250`.
- moved mean incident Fhat `-0.030727` vs active `0.000000`; top-quartile share `0.696310`.

| run | cut reduction | original-cut reduction | reassigned | fraction | Jaccard moved |
|---|---:|---:|---:|---:|---:|
| curvature | 0.558508 | 0.558508 | 1057 | 0.515107 | 1.000000 |
| global shuffle | 0.532488 | 0.474762 | 1045 | 0.509259 | 0.763423 |
| degree matched | 0.489140 | 0.466489 | 1057 | 0.515107 | 0.859279 |

**UNSTABLE**
