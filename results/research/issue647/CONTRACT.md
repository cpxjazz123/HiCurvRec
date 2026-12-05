# Issue #647 contract

## Mechanism
`OverlapDampedCurvKernelRQ v2` uses the #579 adaptive product constant-curvature double kernel and applies per-edge Jaccard damping only to the spherical gain:

$$K_{\text{sph}}^{\text{damp,v2}} = 1 + \beta_+ (1-\phi)\left[\tfrac12 e^{-D_+^2/(2\sigma_{+,c}^2)} + \tfrac12 e^{-D_+^2/(2\sigma_{+,f}^2)}\right]$$
$$K = K_{\text{hyp}}(D_{\text{full}}) K_{\text{sph}}^{\text{damp,v2}}$$

with `phi = |N(u)∩N(v)| / |N(u)∪N(v)|`, self-loops removed first.

## Root cause addressed
#646 dropped the fine-scale term and used a two-times-too-large denominator, so the single coarse kernel exceeded the #579 two-scale kernel and damping could not reduce it.

## Causal path
The spherical gain enters `kernel_adjacency`, hence the graph diffusion target, hence the RQ-VAE readout target. Restoring the two-scale basis makes `phi=0` exactly #579; `(1-phi)` then only reduces the gain.

## Falsifiable predictions
- `phi=0` reproduces the #579 two-scale kernel within `1e-12`.
- `0<phi<=1` gives `1 <= K_sph < K_sph(phi=0)`.
- Real graph kernel min/max/weight mean are <= #579.
- Stage3 `test_R@10 >= 2,481` passes gate A.

## Decision
Gate A pass => migrate to graphm3 next; fail => retire the mechanism only after confirming zero implementation defects.
