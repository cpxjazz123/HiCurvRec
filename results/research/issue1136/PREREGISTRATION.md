# Issue #1136 pre-registration - relative Ollivier-Ricci prior screening

Protocol v2 (2026-12-13): deterministic source cap added **before observing m4/ffl/recip**.
The uncapped m4 run exceeded 10 minutes; the cap is a runtime control, not a result-driven
filter. For every motif at most `MAX_SOURCES=30` candidate sources are kept, ordered by
`sha256("42:<item>")`; all comparable pairs of the kept sources are still evaluated exactly.
m3 has 17 sources and is unchanged. The earlier uncapped wedge result (482 sources, 22,689
pairs) is retained separately as a sensitivity check, not as the primary result.

Protocol v3 (2026-12-13): exact ORC is additionally restricted to candidate sources with
`degree <= MAX_DEGREE=64` **before observing m4/ffl/recip**. A degree-777 m4 source made
one LP support matrix 778x778 and again exceeded ten minutes. The degree cap is a
pre-result runtime control; it is applied to all five motifs and the v2 m3/wedge results
are retained as sensitivity checks only. The final source sample is the first 30
degree-eligible sources by `sha256("42:<item>")`, or all of them when fewer.

Protocol v4 (2026-12-13): at most `MAX_PAIRS_PER_SOURCE=200` comparable pairs per kept
source, again fixed **before observing m4/ffl/recip**. The m4 graph can yield >2,000 pairs
for a degree-64 source; the exact LP cost is quadratic in degree and this cap bounds a
single motif to at most 6,000 pairs. Pair selection is by `sha256("42:<source>:<b>:<c>")`,
label-free. m3/wedge have fewer than 200 pairs per source and are unchanged.

Implementation note (not a protocol change): `W1` is solved with POT `ot.emd2`
(network simplex, one thread), not the earlier scipy `linprog`; both solve the same
exact uniform-marginal transport problem. The LP was a runtime bottleneck.

Protocol v5 (2026-12-13, runtime-only): final caps are `MAX_SOURCES=20`,
`MAX_DEGREE=48`, `MAX_PAIRS_PER_SOURCE=50`. These are above the pre-registered support
floor (20 sources, 100 pairs) and were fixed before observing m4/ffl/recip. The earlier
v4 cap values (30/64/200) are retained only as a runtime-sensitivity note; no m4
outcome under v4 was observed.

Locked before reading any validation outcome. This is an offline, training-only
diagnostic; no Stage2/SID/Stage3/Stage4/R2 and no test set.

## Data and temporal split

- Input: `results/stage0_build_parquet_2018/train.parquet` only.
- Native pair: `(seen_history[-1] -> target)` per row.
- Split per user, preserving row order:
  - first 50%: early graph;
  - next 25%: calibration (recorded, not used for tuning);
  - last 25%: independent validation.
- Early graph is built only from early pairs. Curvature is computed only from it.
- Item ids are the frozen contiguous `0..9921` mapping.

## Motif graphs

The five registered motif constructions are reused from their source trees:

- m3: `A_triangle = (A^2) ⊙ A`.
- wedge: `A_uv = B_uv (d_u+d_v-2-2 t_uv)` on real edges.
- m4: de-chorded 4-ring motif, `C>=2`, top-50 per row.
- ffl: `W_FFL = B ⊙ (B^2 + B B^T + B^T B)`; directed support `W_FFL`.
- recip: `A = B ⊙ B^T`.

`m3`, `wedge`, `m4`, `recip` are evaluated as undirected motif graphs. `ffl` is
evaluated with directed out-neighbour distributions and directed shortest paths;
it is **not** silently symmetrized. If its support is insufficient it is marked
`COVERAGE_INSUFFICIENT`.

## ORC estimator

For each edge `(u,v)` in the early motif graph:

- `mu_u` is lazy uniform over out-neighbours (undirected: neighbours):
  `alpha=0.5`, remaining mass uniform over neighbours; degree-0 nodes skipped.
- Ground distance is unweighted shortest-path distance on the early motif graph
  (directed for ffl, undirected otherwise).
- `W1(mu_u, mu_v)` is solved exactly by linear programming (uniform marginals).
- `kappa(u,v) = 1 - W1 / dist(u,v)`; edges with no finite distance are skipped.
- Relative curvature at source A: `kappa_rel(A,B) = kappa(A,B) - mean_B kappa(A,B)`.
  This row normalisation does not change ranking; it is reported only.

## Comparable pairs and validation

- Candidate edges: early motif edges incident to a validation source.
- For source A, a neighbouring item B is positive if the validation split
  contains at least one `A -> B` pair, otherwise negative.
- Only sources with at least one positive and one negative neighbour, and at
  least two early neighbours, are used.
- Pairs B/C are comparable when
  `|w_AB - w_AC| / max(w_AB,w_AC) <= 0.25` (both weights > 0); ties on the
  behavioural label or on a score are excluded.
- Pre-registered scores:
  - raw: `w`;
  - ORC: `w * exp(clip(kappa_rel, -3, 3))`;
  - shuffle: same expression with the source's `kappa_rel` values permuted
    among the source's evaluated early neighbours (200 permutations, seed 42).
- Main metric: pair ordering concordance (higher score predicts the positive
  edge). Report overall pair count, source count, behavioural edge coverage,
  source-grouped bootstrap 95% CI (1000 resamples), and the shuffle 95th
  percentile.

## Support and positive rule

- Minimum support: `>=20` sources and `>=100` comparable pairs.
- `WORTH_PILOT` only if support is met and
  `ORC concordance - max(raw concordance, shuffle q95) >= 0.02`
  and the source-bootstrap 95% CI lower bound is `>0.5`.
- Otherwise `NO_EVIDENCE`; below support `COVERAGE_INSUFFICIENT`.
- The allowed conclusion includes 0/5; no test-set tuning.

## Structural statistics

For each motif report nodes, edges, components, isolated nodes, degree>=2
fraction, sampled early-edge curvature mean/std/IQR, near-constant share,
validation source/edge coverage, and calibration/validation sizes. A sample of
at most 1000 early edges (fixed seed) is used for the curvature distribution;
all candidate edges are computed exactly.
