# Issue #507 contract — repaired curvature manifold (`graphm3_curv2`)

## Mechanism

Candidate `stage2_RQ-VAE/TIGER_2018_graphm3_curv2_rq` copies the Euclidean
`graphcoord/TIGER_2018_graphm3_rq` tree and re-implements the κ-Stereographic
mechanism of #505 with four audited fixes:

1. **Single subtraction in `init_codebook`** — the parent
   `VQLayer.init_codebook` already returns `x - e`; the fixed layer keeps the
   pre-quantization residual `prev`, runs KMeans on it, and subtracts the
   manifold step exactly once.
2. **Full curvature gradient** — only the tangent inputs and codebook entries
   are detached; ``exp0(..., c)`` keeps ``∂/∂c`` in both numerator terms.
3. **Jacobi local calibration** — the global pair ratio is replaced by the
   per-sample isotropic Jacobi factor

   $$J_\perp(R;c)=\begin{cases}\sinh(2\sqrt{|c|}R)/(2\sqrt{|c|}R),&c<0\\
   1-\tfrac23 cR^2+\tfrac{2}{15}c^2R^4,&|c|<10^{-6}\\
   \sin(2\sqrt{c}R)/(2\sqrt{c}R),&c>0\end{cases},\qquad
   s_{\text{iso}}^2(R;c)=\frac{1+(d-1)J_\perp^2}{d},$$

   which cancels the local VQ contraction ``1 − (d−1)/d · 2/3 cR²`` 1:1.
4. **Safe norms** — ``safe_norm(z)=sqrt((z·z).clamp_min(1e-24))`` in every
   distance/norm, so coincident points keep finite gradients.

VQ loss:

$$\mathcal{L}_{vq,\ell}=\frac1d\,\mathbb{E}\Big[\frac{d_{c_\ell}(p_{sg},q)^2+\beta\,d_{c_\ell}(p,q_{sg})^2}{s_{\text{iso}}^2(\|r\|;c_\ell)}\Big],$$

with all curvatures anchored at zero (``c=0`` reproduces the Euclidean RQ
component by component). The frozen #488 triangle target is reused unchanged;
the readout uses the geodesic log-residual divided by the target-radius
``s_iso``.

## Predictions

- H45: with the biased calibration removed, the axis-aligned/isotropic data no
  longer pushes curvature to ``+c_max``; curvature stays near zero or follows
  the true geometry, and the score recovers toward Euclidean `graphm3`.
- H46: the fix changes the SID layout enough to beat Euclidean `graphm3`.
- H47: the curvature mechanism is still net-negative even when implemented
  correctly (score between #505 and `graphm3`).

## Boundaries

`FROZEN`; single run, seed 42, no ablation/multi-seed (§19g).
