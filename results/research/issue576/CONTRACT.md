# Issue #576 contract — DeflatedRicciRQ

## Mode

`FROZEN`.  The issue authorizes the mechanism and its dedicated tests, not public
infrastructure.  Candidate trees are file-for-file copies of
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq` and
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`; only the mechanism modules,
target wiring and dedicated tests change.

## Mechanism

1. **Full-strength signed Ricci double kernel** (inherited unchanged from the
   `#572` zero-defect implementation):
   `c*` and `g_dist` are calibrated by `curvdiff`; `beta_-` uses negative
   curvature, `beta_+ = g_dist * max(c*)`, `D_+` squares and sums only positive
   block distances, and the spherical exponent does not contain `beta_+`.
   `W^(ricci) = W^(motif) * K^(hyp) * K^(sph)`.
2. **Stationary-mode deflation**:
   for `G = S + 0.5 S^2` with `diag(G)=0`, compute components of `W^(ricci)`,
   the unit stationary vector per component
   `phi_m(i)=sqrt(d_i / sum_{j in C_m} d_j)`, and the orthogonal projector
   `P0 v = sum_m phi_m (phi_m^T v)`.  The semantic SVD reads
   `A = (I-P0) G (I-P0)` with the frozen `svds(k=32, v0=seed 42, tol=1e-10,
   maxiter=10000)` and the standard sign rule, then `standardize`.
3. Everything else (model, `graphcoord.py`, motif files, optimizer, schedule,
   batch, seed, loss) remains byte-identical to the corresponding baseline.

## Root cause targeted

Measured graphm3 leading modes are `1.5000 x3, 1.4975`; the issue's claim of 32
trivial modes is false (see `DIAGNOSIS.md`).  The mechanism removes the actual
four leading stationary/near-stationary directions and tests whether the freed
dimensions improve Stage3.  It does **not** reproduce the archived `#488`
target, because that target is a different SciPy result.

## Causal path

`P0` removes the measured leading directions; the remaining SVD coordinates are
computed only from the orthogonal complement.  This changes the target
geometry that the RQ-VAE readout is trained to match, which changes SID
assignment and therefore Stage3 recall.

## Falsifiable predictions

| prediction | metric | direction |
|---|---|---|
| graphm3 no longer spends top ranks on the `1.5`/`1.4975` modes | `deflated_top` and orthogonality in target identity | top-10 below the removed modes; orthogonality `<1e-12` |
| gate A holds | graphwedge Stage3 hits | `>= 2,481` |
| gate B holds | graphm3 Stage3 hits | `>= 2,468` |
| the mechanism is not a no-op | target digest and Stage3 paired hits | digest differs from #574; hits not identical |

## Frozen acceptance

1. Baseline SHA and per-file copy hashes in `PROVENANCE.json`.
2. Dedicated tests: stationary nullspace, symmetry, deflation removes the true
   component modes, hash-bound target, all `#572` regression tests, DDP smoke.
3. Stage2: four ranks, 1024/rank, global 4096, 1000 epochs, seed 42.
4. SID admission `allow=true` with all metrics.
5. Stage3: four ranks, 150 epochs, seed 42, beam 20, same-run traces.
6. Stage4 `PASS`, `archive_ready=true`, `issues=[]`.
7. Paired report on the same 24,772 test rows against the corresponding
   Euclidean baseline, `#572`, `#574`, `base_rq`, R2 163 and R2 123.
