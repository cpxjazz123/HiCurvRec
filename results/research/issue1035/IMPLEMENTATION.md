# Issue #1035 U1 CANP — implementation and blocking finding

Implemented exactly as specified: five candidates
`TIGER_2018_graph{m}_geokernel_u1_canp_rq` copied from
`stage2_RQ-VAE/graphcoord/TIGER_2018_graph{m}_rq`, a byte-identical shared
`canp.py` (SHA-256 `0fb23c5e…` in all five), per-candidate wrappers, six unit tests
each, target NPZ + identity JSON, and target-level diagnostics.

Constants are the pre-registered shared set `C0=1.0, gamma=0.35, Z=2.5, EPS=1e-12`;
there is no per-motif constant and no motif name inside `canp.py`.

## Blocking finding: CANP cancels under symmetric degree normalisation

`canp.py` applies `A' = D_p A D_p` and then hands `A'` to the Phase 1 builder.
Every Phase 1 builder normalises by the degree of the matrix it receives:

```
S = D^-1/2 A D^-1/2,   D'_ii = p_i^2 D_ii
S' = D'^-1/2 (D_p A D_p) D'^-1/2
   = D^-1/2 p^-1 (p A p) p^-1 D^-1/2
   = D^-1/2 A D^-1/2 = S
```

The node potential therefore cancels **exactly** on any candidate whose builder
re-normalises after the potential is applied. `cancellation_proof.py` verifies this
numerically: the motif graph is bitwise unchanged for **m3, wedge and m4**
(`max_abs_graph_delta = 0.0`, `nnz_graph_delta = 0`), and the resulting target
digest equals the Phase 1 builder digest. Only ffl and recip move, because their
directed motif construction mixes binary structure with weights and is not purely
degree-normalised.

`canp_diag.json` shows the same: Procrustes vs the Phase 1 builder is exactly
`0.0` for m3, wedge and m4, and `0.70`/`2.25` for ffl/recip.

## Acceptance status

| item | status |
|---|---|
| 5 candidates, `model/*.py` zero diff | PASS |
| shared `canp.py` SHA-256 + shared constants | PASS |
| zero curvature / zero gamma bitwise | PASS |
| positive bounded, no self loops, symmetry | PASS |
| gradcheck, universal-constants, no-branch tests | PASS |
| target diagnostics non-degenerate on all 5 | **FAIL** (3/5 are exact no-ops) |
| no Stage2/SID/Stage3/Stage4 | PASS |

Per the issue's own rule ("不得伪造", "若...fail-closed"), this cannot be reported as
a passing first segment: the specified mechanism provably cannot change the target
on m3/wedge/m4, so a second segment would reproduce Phase 1 exactly there and
cannot reach 5/5.

## Minimal correction for a follow-up issue (not applied here)

Apply the rank-1 kernel to the **already normalised diffusion operator** rather than
to the raw adjacency: `S' = D_p S D_p` (equivalently `K ⊙ S` with `K_ij = p_i p_j`),
then `G = S' + 0.5 S'^2`, explicit zero diagonal, SVD32, standardize. This keeps the
issue's stated kernel `K_ij = p_i p_j`, keeps zero-curvature degeneracy, and does not
cancel. It changes the hard-constrained step 8, so it needs an owner decision in a
new first-segment issue rather than a silent change here.

## Evidence

`canp_diag.json`, `cancellation_proof.json`, the five trees' test logs, and the
target/identity files under `results/research/issue1035/`.

No training, no Stage2/SID/Stage3/Stage4, no replay; `model/*.py` untouched.
