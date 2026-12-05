# Issue #654 diagnosis

#650 showed that a Forman sign gate is nearly always 1 on the sparse wedge graph (bridge share 0.999983) and cannot separate local densities. The new mechanism replaces the global Q25/Q50 bandwidths by node-local self-tuning bandwidths: `sigma_u` is the k-th nearest local geodesic distance, `sigma_uv=sqrt(sigma_u sigma_v)`, with the global `rho=Q50/Q25` scale ratio. Isolated nodes fall back to the global fine band.

## Real graph audit
- `sigma_full` Q10/Q50/Q90/mean `2.6868/3.3210/4.4666/3.5317`; `sigma_pos` `0.8734/1.1764/1.4440/1.1610`.
- Fallback share `0.01179` (117/9,922 nodes).
- `rho_full=1.3372`, `rho_pos=1.1794`.
- Kernel: min `1.0`, max `1.26649`, mean `1.11087`, weight mean `0.70387`. The self-tuned bands are wider than the global ones, so the mean gain is above #579's `0.67189`; this is the intended local-density effect, not a bound violation.

## Hypothesis
Global bandwidth under-gains sparse regions and over-gains dense regions; local bands make the gain scale-consistent. Gate A `>=2,481` will test it.
