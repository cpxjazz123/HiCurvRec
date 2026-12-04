## #635 closed: Procrustes fusion — gate active, gate A missed by 8

- Stage3 `2,473 / 24,772` (`R@10=0.0998305`), gate A `2,481` **FAIL** (-8).
- Gate is correct: `rho 0.91917 -> 0.95587`, `g_rank=0.45402`, `g_dist=0.40509`, `lambda=1.0`. Procrustes orthogonality `2.7e-15`, mean row cosine `0.065 -> 0.533`.
- vs #501 `+22`; vs #612 `-38`; vs #579 `-137`. L2 improves (`7,745`) but L1 rises to `12,449`.
- Aligning the curvature target to the Euclidean frame destroys the L1 discrimination of unaligned #579; the strict λ=0 equivalence path is implemented and unit-tested but graphwedge selects λ=1.
- Stage2 collision `0.040919`; SID gate pass with warnings; Stage4 PASS; R2 `r2:genrec/336/`. Evidence `results/research/issue635/`.
