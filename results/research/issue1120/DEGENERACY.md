# Issue #1120 whitebox finding - degenerate top-64 heat subspace

**Verdict: REJECTED_DEGENERATE_TOP64. No Stage2/SID/Stage3/Stage4.**

## What was built

- Candidate tree: `stage2_RQ-VAE/TIGER_2018_graphrecip_v49_heatkernel_rq`
  (copy of `euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq`).
- `heatkernel.py` implements a fixed reciprocal graph `A`, symmetric normalised
  `S = D^-1/2 A D^-1/2`, `L = I - S`, exact Ollivier mean absolute curvature,
  `t = exp(-kappa_mean)`, `H_t = exp(-tL)`, top-64 eigenpairs, rank 32.
- `t = 0.7097252497948912`, `kappa_mean = 0.34287735595967994`.
- Built target: SHA `24f9749304e0ce77efda047841801a5038fc2ff8db86e086a10b7b0b846b5f21`,
  digest `57fd533be40127548aef15c813e46e896469ecfad08073b2732e4d67a7e5d76c`.
- Tree tests: `68 passed` (`pytest_all.log`).

## Blocking defect

The reciprocal graph's **2,052 valid nodes form 235 weak connected components**.
`L = I - S` therefore has at least 235 zero eigenvalues. The requested top-64
eigenspace consists entirely of these zero modes:

| quantity | value |
|---|---:|
| valid nodes | 2,052 |
| weak components | 235 |
| selected top-64 eigenvalue range | `[-2.79e-15, -6.49e-16]` |
| heat weights `exp(-t*lambda)` | `[1.0000000000000004, 1.000000000000002]` |
| `max |weight - 1|` | `2.00e-15` |
| target change between `t = 0.7097` and `t = 1` | `8.88e-16` |

So the selected subspace is the component-indicator subspace; `H_t` is
effectively the identity on it. The curvature-derived heat time `t` has no
effect on the target at machine precision. This violates the issue's core
mechanism: curvature must determine the heat-kernel time used by the target.
It also means the target would be an uninformative component partition, not a
curvature-scaled diffusion operator.

## Consequence

The implementation is left as read-only historical evidence. It must not be
used for training. A valid follow-up would have to either:

- define the heat operator on a connected valid subgraph, or
- explicitly use the first 64 **nonzero** Laplacian modes,

but either choice changes the pre-registered target definition and requires a
new issue. Per the no-silent-redefinition rule, neither was done here.

## Verification

- `results/research/issue1120/DEGENERACY.json`
- `results/research/issue1120/degeneracy_check.log`
- `results/research/issue1120/pytest_all.log` (`68 passed`)
- `results/research/issue1120/target/target_identity.json`
