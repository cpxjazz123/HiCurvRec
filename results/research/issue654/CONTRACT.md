# Issue #654 contract

## Mechanism
`sigma_u` = distance from u to its k=3 nearest graph neighbour; `sigma_uv=sqrt(sigma_u sigma_v)`; `rho=Q50/Q25`; `K_sph = 1 + beta_+ * [0.5 exp(-D+^2/(2(rho sigma_uv)^2)) + 0.5 exp(-D+^2/(2 sigma_uv^2))]`; `K_hyp` uses the same local band on D_full. Isolated nodes fall back to the global fine band.

## Invariants
`c=0 => beta=0 => K=1`; uniform sigma reproduces the global kernel; kernel non-negative and bounded by `1+beta`.

## Gate A
`test_R@10 >= 2,481`; else retire after confirming zero defects.
