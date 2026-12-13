# Issue #1137 diagnosis - standard Forman is degree-equivalent here

## Curvature facts

- Edges: 3,578 on the fixed reciprocal graph.
- `s = mean|F| = 35.5240357742`.
- Signed `F`: min `-139`, max `3`, mean `-35.18809`.
- Degree term `4-d_i-d_j` variance `2000.8465`; triangle term `3T` variance
  `346.7626`. `corr(Fhat, 4-d_i-d_j)=0.92592`; `corr(Fhat, 3T)=-0.42047`.
- Standard Forman is dominated by degree on this graph, as expected at a hub
  with degree ~100.

## Gate result: FAIL / degree-equivalent

- Edge-level `Spearman(Fhat, d_i+d_j) = -0.966963`.
- The pre-registered hard gate is `|rho| <= 0.9`; `0.966963` fails.
- This is not a training negative: **no Stage2/SID/Stage3 was run**.
- The correct reading is that v57 cannot be distinguished from a degree
  weighting on this graph.

## Other gates

- `max t_C lambda_2 = 1.01426`, `max t_C lambda_max = 126.127`.
- `beta` max `0.52583`; all components satisfy `beta <= 0.9`.
- heat rank: overall min `1`; rank scope components (`size>=8`) = `4`;
  rank-bad coverage only `3.31%` (threshold `5%`), so the rank gate does not
  trip.
- moved items `1,576/2,052 = 76.80%`; not inert.
- Target displacement norm: min `0`, mean `0.33265`, max `6.51467`.

## Resolution disclosure

- `235` components. `195` are dyads (`390` items); the largest component has
  `1,456` nodes; `distinct_t_beta_pairs = 15`.
- A negative or a gate failure here can only be read as a **component-level**
  modulation limitation, not as evidence that edge-level curvature is useless.
