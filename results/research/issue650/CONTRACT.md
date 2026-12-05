# Issue #650 contract

## Mechanism
`K_sph(u,v) = 1 + beta_+ * 1[F(u,v)<=0] * g_two_scale(D_+(u,v))`, with enhanced Forman `F=4-d_u-d_v+3t` on the frozen binary Wedge graph and the #647 two-scale `g`.

## Invariants
- `c=0 => beta=0 => K=1`.
- All edges `F>0` => `K_sph=1` exactly.
- `F<=0` edges equal the #647 `phi=0` two-scale kernel.
- `F>0` edges weight exactly 1.

## Gate A
Frozen Stage3 `test_R@10 >= 2,481`; else retire the mechanism after confirming zero defects.
