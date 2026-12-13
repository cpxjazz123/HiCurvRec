# v63 hypothesis - cell-locked curvature suffix transport (CLCS)

## Boundary

Stage-2 only. No Stage3 rerank, inference postprocess, replay, seed sweep,
threshold scan, Stage4 or R2. This is a hypothesis and operator prototype, not
a training run.

## Diagnosis that v63 must address

v62 moved only `155/9,922` target rows, but its Stage3-visible SID changed
`5,586` L3 tokens (56.30% of items) and `786` L4 tokens. Those changed items
account for `23,086/131,837 = 17.51%` of Stage3 target events; the direct 155
items account for only `873 = 0.66%`. H1 (direct-row exposure) is refuted as the
sole cause; H2 (Stage2 assignment rebalancing) and H3 (shared T5 decoder
coupling) are supported; H0/H5 remain inconclusive under the single-run rule.

The leak channel is therefore the **suffix-token distribution**, not a literal
155-item list. v63 removes that channel by construction rather than tuning its
amplitude.

## Operator

On the canonical visible graph, compute signed orthogonal Forman curvature
`kappa_e` and the closed weights

`w_e = exp(-eta*kappa_e)`, with
`eta = 0` if `ptp(kappa) <= 1e-15` or `mean(|kappa|)=0`, else
`eta = 1/mean(|kappa|)`.

Define the normalized Laplacian `L(w)` and the curvature-diffused target

`T_kappa = T0 + (H_t(W(kappa)) - H_t(W(1))) T0`,
`H_t = exp(-t L)`, `t = 1/lambda_max(L(0))`, using Chebyshev `K=64` at
`tol=1e-10`.

For each frozen `(L1,L2)` cell `c`, compute the deterministic unit direction
`u_c` from the top left-singular vector of the centered `T0[c]` (sign fixed by
the largest-magnitude coordinate). Let `rank_c(T)` be the order of rows by
`T @ u_c`, with item id as the deterministic tie-break. The v63 export is

`T63[rank_c(T0)] = T0[rank_c(T_kappa)]` for every cell `c`.

This is an **order-preserving permutation of T0 inside each cell**, so the
multiset of complete suffix target rows in every frozen `(L1,L2)` cell is
bitwise Phase 1's; only the item-to-row association changes. L1/L2 codebooks
and assignment cost are untouched.

## OFF / zero flow

`eta=0`, all `kappa=0`, or all `kappa=c` returns a bitwise copy of `T0`; the
zero-flow SID is a bitwise copy of the Phase-1 four-code table. The prototype
uses `array_equal`, not a tolerance.

## Falsifiable prediction

One frozen single-card Stage2 and one frozen Stage3, no tuning:

- `PASS`: `L1 >= 11,604` and `full > 2,136`;
- `V63_PREFIX_LEAK`: `L1 < 11,604`;
- otherwise `NEGATIVE_VALID`.

If L1 still drops while every per-prefix suffix multiset is exactly Phase 1,
the remaining cause is item-association/shared-parameter coupling; the
cell-lock hypothesis is falsified. No threshold, anchor fraction, seed or motif
name may be changed after the result.

## Prototype evidence

`v63_operator.py` and `tests/test_v63_operator.py` are offline-only. They test
the zero-flow target/SID identity, per-cell multiset preservation, constant/zero
curvature identity, and a finite nonzero target; the log is
`logs/pytest_v63.log` (4 passed). No trainer or Stage3 run is authorized.
