# Issue #579 contract — RicciSignedKernelRQ v3

## Mode

`FROZEN`.  Candidates are copies of the graphcoord baselines; only the kernel
modules, explicit zero-diagonal helper, target wiring and dedicated tests change.

## Mechanism

1. Keep the #572 full-strength signed Ricci double kernel:
   `beta_- = min(0.8, 2 max(0,-c*))`, `beta_+ = g_dist max(0,c*)`,
   `D_+ = sqrt(sum_{c*>0} d_k^2)`, spherical exponent without `beta_+`.
2. Replace the target diffusion construction with
   `zero_diag_diffusion_matrix`:
   `s,g,degree = GC.diffusion_matrix(a)`;
   subtract `diag(g)` explicitly; assert `max |diag(g)| == 0`;
   run `GC.truncated_svd(g, rank=32, seed=42)` and `GC.standardize`.
3. Do **not** deflate stationary modes; keep the principal component.
4. Keep `graphcoord.py`, `model/` and motif files byte-identical to their
   baselines.

## Root cause

Real graphm3/wedge CSR diffusion matrices are non-canonical and SciPy 1.13.1
`setdiag(0.0)` leaves the diagonal entries; explicit subtraction fixes it.
The archived #488 spectrum is close but not identical to the repaired spectrum
(see `DIAGNOSIS.md`).

## Falsifiable predictions

| prediction | metric | direction |
|---|---|---|
| repaired diffusion has no diagonal | `diagonal_max_abs` | `0.0` |
| repaired graphm3 reaches gate B | Stage3 hits | `>= 2,468` |
| repaired graphwedge reaches gate A | Stage3 hits | `>= 2,481` |
| the fix is not a no-op | target digest vs #576/#572 | differs |

## Acceptance

1. Baseline/candidate hashes and input hashes in `PROVENANCE.json`.
2. Tests: K3 zero-diagonal/1.25, real graphm3 repaired spectrum, all #572
   regressions, DDP smoke.
3. Stage2 four ranks, 1024/rank, 4096 global, 1000 epochs, seed 42.
4. SID admission `allow=true`.
5. Stage3 four ranks, 150 epochs, seed 42, beam 20, same-run traces.
6. Stage4 `PASS`, `archive_ready=true`, `issues=[]`.
7. Paired analysis against #488/#572/#576/base_rq/R2 163/R2 123.
