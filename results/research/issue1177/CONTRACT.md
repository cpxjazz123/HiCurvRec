# Issue #1177 v63 CLCS contract

## Operator

For the canonical reciprocal-forward adjacency `A = B .* B^T`, `F_orth` gives
signed edge weights `w_e = exp(-eta * kappa_e)`, with `eta = 1/mean(|kappa|)` or
`0`; `L(w) = D(w)^-1/2 (D(w)-W) D(w)^-1/2`, `t = 1/lambda_max(L(0))`, and
`H_t` is the fixed `K=64`, `tol=1e-10` Chebyshev heat operator.  The certified
spectral bound is independent: `lam_upper = 2.0`; a larger `lambda_max` raises.

`T_kappa = T0 + (H_t(W(kappa)) - H_t(W(1))) T0`.

## Cell lock

For each frozen Phase-1 `(L1,L2)` cell, center `T0[c]`, take the top right
singular vector of `T0[c]`, fix its sign deterministically, and sort both
`T0` and `T_kappa` projections with item-id tie-breaks.  The permutation is
`T63[rank_c(T0)] = T0[rank_c(T_kappa)]`.

- every row is a permutation of `T0` inside its cell;
- the complete cell row multiset equals Phase 1;
- rank deficiency/degenerate top singular value/single-item cells are no-op;
- zero curvature (`eta=0`, all-kappa-zero, all-kappa-equal) is bitwise `T0`;
- no motif name, threshold or test-hit selection is used.

## Export

`v63_export.py` freezes L1/L2 and only permutes suffix columns within each
Phase-1 cell.  `g1_check` must report `0/9922` on both prefix columns; the
four-code table must have 9,922 unique rows; a plain `get_indices` export is
rejected.

## Real preflight

`T_kappa` moves 1,580 rows; `T63` moves 72 rows; relative norm
`0.06066315648260001`; cells 1,575; `lambda_max_upper=2.0`; no training.
