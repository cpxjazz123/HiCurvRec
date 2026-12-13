# v63 mathematical contract (written gate; no training)

## Mechanism name

**Cell-Locked Curvature Transport (CLCT)**. Stage-2 only. The baseline RQ-VAE
Sinkhorn assignment remains unchanged; the mechanism acts on the L3 target and
on the Stage-2 export transport. No Stage3 rerank, inference postprocess,
threshold scan, motif lookup, or selection-distance addend is used.

## Inputs

- `T0 in R^{N x d}`, `d=32`: frozen Phase-1 L3 target (`results/research/issue956/...`),
  with valid mask `Omega subset {0,...,N-1}` and `T0[not Omega]=0`.
- `p_i=(l1_i,l2_i)`: frozen Phase-1 prefix tokens, integer arrays of length `N`.
- `s_i^0=(l1_i,l2_i,l3_i,l4_i)`: frozen Phase-1 complete four-code SID; all
  `N=9,922` rows are unique.
- `G=(V,E)`: canonical reciprocal-forward adjacency `A = B .* B^T` on the
  visible graph (the v61/v62 curvature graph); edge curvature `kappa_e` is the
  degree-stratified orthogonal Forman-Ricci curvature.
- A Stage2 target head `h` trained in the v63 candidate; it is not a new
  public framework component.

## Curvature diffusion

For edge curvature `kappa_e`:

```
eta   = 1 / mean_e |kappa_e|                    if mean_e |kappa_e| > 0
eta   = 0                                       otherwise
w_e   = exp(-eta * kappa_e)
w_e   = w_e / mean_e(w_e)                       (mean-normalised)
W_ij  = w_e for an edge e=(i,j), else 0
D     = diag(sum_j W_ij)
L(W)  = I - D^{-1/2} W D^{-1/2}
lam0  = lambda_max(L(1))
lamk  = lambda_max(L(W))
lamU  = max(lam0, lamk)                         (certified Chebyshev scale)
t     = 1 / lam0                                 (closed heat time)
H(W)  = exp(-t L(W))
T_k   = T0 + (H(W) - H(1)) T0
```
The reciprocal-forward graph gives `lam0 = 1.9999999999999987` and
`lamk = 1.999999999999998`, so `lam0` is an upper bound on this graph; the
implementation still records and checks `lamU = max(lam0, lamk)` so a future
graph cannot silently violate the Chebyshev scale. Both heat-kernel calls use
`lamU`; the assertions are `lamk <= lamU + 1e-10` and `lamU <= 2 + 1e-10`.

`H(W)` is evaluated by the fixed Chebyshev polynomial `K=64`, `tol=1e-10`,
inherited from the frozen v62 operator. These are numerical constants, not
tuned thresholds. No motif name or per-motif branch enters the computation.

**Zero-flow identity.** If `eta=0`, all `kappa_e=0`, or all `kappa_e=c` for one
constant `c`, then `W` is the unweighted graph, `T_k=T0` bitwise. The prototype
short-circuits this case and returns `T0.copy()`; no floating subtraction is
allowed to introduce a nonzero delta. If `T_k=T0`, then `T63=T0` and the
exported four-code SID is the Phase-1 SID bitwise.

## Prefix-cell permutation

Let `C_p={i in Omega: (l1_i,l2_i)=p}` for every realised prefix cell `p`.
For each non-empty cell:

```
U_p = centered T0[C_p]
u_p = Vt[0] (top right singular vector of U_p)
      sign fixed so the largest-|.| coordinate is positive;
      ties use the smallest coordinate index
      u_p = 0 (identity) if |C_p|<2 or sigma_1(U_p) <= 1e-12
      or (sigma_1 - sigma_2) <= 1e-12 (degenerate top direction)
a_i = <T0_i, u_p>
b_i = <h(q_i^3), u_p>          (learned target-head projection)
```

Sort `C_p` ascending by `(a_i, i)` and by `(b_i, i)`; let the rank orders be
`i_0,...,i_{m-1}` and `j_0,...,j_{m-1}`. Define

```
pi_p(i_k) = j_k
T63_i = T0[pi_p(i)]             for i in C_p
T63_i = 0                       for i not in Omega
```

`pi_p` is a bijection on `C_p`. `T63` is therefore a row permutation of `T0`
inside every prefix cell: the multiset `{T0_i : i in C_p}` is unchanged. The
Stage2 target head is trained against `T63`; the baseline RQ-VAE and Sinkhorn
assignment are unchanged.

## Stage-2 export transport

After training, the complete suffix transport inside cell `C_p` is

```
s_i^63 = (l1_i, l2_i, l3[pi_p(i)], l4[pi_p(i)])    for i in C_p
```

where `(l3[j], l4[j])` is the Phase-1 suffix of item `j`. This is a bijection
of Phase-1 complete suffixes inside each cell. Consequently:

- L1 and L2 columns are bitwise Phase-1;
- every `(L1,L2)` cell has exactly the Phase-1 multiset of `(L3,L4)` suffixes;
- the global L3 histogram is exactly Phase-1;
- all `9,922` four-code rows remain unique (a bijection preserves uniqueness).

This is a Stage-2 export transport, not a Stage3 operation and not a
selection-distance addend. It removes the v62-observed token-histogram channel:
v62's `5,586` L3 changes and `6,382` histogram L1 distance become `0` by
construction, independent of the learned codebook's raw assignment.

## OFF path

The OFF path is a hard bypass, not a trained approximation:

```
off_target(T0) = T0.copy()          # bitwise
off_sid(SID0)  = SID0.copy()        # bitwise
```

- The prototype tests assert `np.array_equal` on the archived Phase-1 target and
  the complete four-code Phase-1 SID, and on synthetic zero/constant curvature.
  The OFF path does not consume a v63 checkpoint and does not rerun Sinkhorn.
- Chebyshev accuracy is checked with `scipy.linalg.expm` on the largest
  component of a small connected fixture (max error <= `1e-10`) and with
  `scipy.sparse.linalg.expm_multiply` on the real graph. A dense `expm` on the
  real 9,913-node component is infeasible; the real-graph check uses the sparse
  reference plus the spectral bound.

## Numerical and edge-case rules

- Inputs are float64 for the target/operator; SID tokens are int64.
- Empty graph, singleton cell, zero-variance cell, and non-finite SVD result
  use the identity permutation (fail closed to Phase1, never invent a code).
- Invalid rows keep `T63=0` and are excluded from `C_p`.
- Tie-break is always item id ascending; no random tie-break.
- Constants `d=32`, `K=64`, `tol=1e-10`, `t=1/lam0`, `lamU=max(lam0,lamk)` are
  frozen by this contract; changing any of them invalidates the v63 hypothesis.
- No motif name, per-motif switch, validation/test interaction, or future
  behaviour enters any step.

## Falsifier and protocol

- Pre-registered Phase-1 single-card gates: `L1 >= 11,604` and `full > 2,136`.
  `L1 < 11,604` is `V63_PREFIX_LEAK` regardless of L2/L3 gains.
- One formal Stage2 run only: `1000` epochs, single card, batch `1024 x 4 =
  4096`, seed `42`, no early stop, no tuning, no multi-seed.
- One Stage3 run under the frozen 150-epoch protocol; no Stage4/R2.
- `COUNT_ONLY=1` default; per-query attribution is `ATTRIBUTION_UNDERPOWERED`
  unless a dump channel is pre-authorized before launch.
