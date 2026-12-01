Completed. Induced role counts were corrected and the target rebuilt.

- Star center now subtracts `tri_n = Σ_u |N(u)∩N(v)| / 6` (triangles inside N(v)), fixing the K4 negative value; P4 interior uses both endpoint directions and excludes every chord; builder rejects negative/non-finite counts before log1p.
- Test coverage: K4 (3,0,0,0,0), path endpoints/interiors, triangle-with-leaf (no false P4/star), permutation equivariance; 6 passed.
- Corrected target sha `77d4e78f…`, digest `f649f18f…`.
- #386's R2 167 used the old target and is explicitly invalidated; retained only as history.
