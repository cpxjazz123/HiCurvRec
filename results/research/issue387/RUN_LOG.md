# Issue #387 — correct induced role counts

- Fixed star-center count: use triangles inside N(v), `tri_n = sum_u |N(u)∩N(v)| / 6`, not triangles through v.
- Kept ordered P4-interior directions (both endpoint sides) and removed all chord cases (`-N(v)-{a}-N(a)`).
- Added builder fail-closed check: counts must be finite and nonnegative before log1p.
- Rebuilt target: `role_targets.npz` sha `77d4e78f…`, digest `f649f18f…`; 9,913 valid / 9 isolated.
- Tests: K4 (triangle=3, star/P4=0), path endpoints/interiors, triangle+leaf (no false P4), permutation equivariance; 6 passed.
- The previous #386 R2 167 run used the pre-fix target and is invalidated as evidence; its historical artifact is retained but must not be used for conclusions.
