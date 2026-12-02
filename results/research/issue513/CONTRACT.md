# Issue #513 contract — signed Gyro-Linear readout and decoder first layer (`graphm3_gyrocurv`)

## Mechanism

Candidate `stage2_RQ-VAE/TIGER_2018_graphm3_gyrocurv_rq` copies
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`. The 3-level residual VQ,
KMeans (`random_state=42`) and the frozen #488 triangle target are unchanged.

1. **Signed product curvature**: four 8-dim subspaces,
   `c_m = 0.5·tanh(α_m) ∈ (−0.5, 0.5)`, `α(0)=0`; `CurvBank` uses
   `weight_decay=0.0` and `lr=5·LR` under the same cosine schedule.
2. **Exact-zero compression**: `a(c)=c²/sqrt(c²+ε²)` (`ε=10⁻⁴`) is exactly
   `0.0` at `c=0`; `r_eff=r/sqrt(1+0.8·a(c)·r²)`; `τ=0.20` normalizes
   `z̄=ẑ/τ`.
3. **Signed geodesic hyperplane distance** for direction cosine
   `μ=clamp(⟨z̄,w⟩/(‖z̄‖‖w‖))`:

   $$d^{c}(\bar z,\hat w)=\begin{cases}
   s^{-1}\operatorname{asinh}(\sinh(s r_e)\mu),&c<-\varepsilon_0\\
   r_e\mu-\tfrac{c}{6}r_e^3\mu(1-\mu^2),&|c|\le\varepsilon_0\\
   s^{-1}\arcsin(\sin(s r_e)\mu),&c>\varepsilon_0
   \end{cases},\quad s=\sqrt{|c|},\ \varepsilon_0=10^{-5}.$$

4. **Gyro-Linear map**:
   `GyroLinear(ẑ;W,b,c)_k = Σ_m τ‖w_{k,m}‖·d^{c_m}(ẑ_m/τ, ŵ_{k,m}) + b_k`;
   at `c=0` (and on the explicit cold path) it is `F.linear` bitwise.
5. **Two ends, shared geometry**: the readout head (`32→32`) and the decoder
   first layer (`32→128`) are Gyro-Linear with the same four curvatures; the
   rest of the decoder is the untouched Euclidean MLP.
6. **Drive**: only content reconstruction and the frozen pointwise motif Huber
   (`GRAPH_WEIGHT_MAX=0.02`, `δ=1`, ramp 500→1000). Cold path `epoch ≤ 500`
   uses `F.linear` and does not touch α; from 501 the bank is active, rebuilt
   per mini-batch, gradient-averaged across ranks and clipped jointly.

## Targeted root causes

H48/H52: the VQ and the loss stay Euclidean/pointwise. H58: no exp/log loop,
so curvature cannot cancel. H59: `a(0)=0.0` exactly and the cold path is
bitwise. H60/H61/H62: does the signed geometry help, is it neutral, or does
curvature collapse again?

## Causal path

Frozen behavior graph → frozen #488 triangle coordinates → pointwise Huber on
`GyroLinear(ẑ)` plus reconstruction through `GyroLinear` decoder first layer →
gradients through `α` and the encoder STE; the VQ selection metric sees no
curvature.

## Falsifiable predictions

- cold stack equals `graphm3` bitwise (values and gradients);
- branch continuity and `∂d/∂c` at 0 matches `−(1/6)r³μ(1−μ²)`;
- `‖z‖=100`, zero and collinear vectors with `c=±0.49` stay finite and
  `sqrt(|c|)r_eff<1.12`;
- both losses independently give non-zero α gradients; cold gives none;
- the required finite-target sign recovery test is included; a 20-seed probe
  records whether it actually holds (H63);
- paired R@10 versus `graphm3`; a positive gain triggers the cross-motif stage.

## Boundaries

`FROZEN`; candidate mechanism and dedicated tests only; single formal run,
seed 42, four cards, 1000 Stage2 epochs, 150 Stage3 epochs, no ablation, no
multi-seed, no baseline retraining.
