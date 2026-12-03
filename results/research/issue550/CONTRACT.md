# Issue #550 contract — CurvDiffWedgeRQ

## Targeted root cause and causal path
- **RC1:** #545's `float(c.detach())` removed `sqrt(|c|)` from autograd, so the curvature
  gradient was wrong. **RC3:** static scales plus per-column z-score made the endpoint
  anisotropic and inflated held-out distortion 10×.
- **Causal path:** fix the full-autograd manifold (`exp → Möbius → log` for every branch), use
  dynamic block RMS scales and one global isotropic endpoint sd; the target then preserves the
  fitted geometry, and the same RQ-VAE/Stage3 protocol tests transfer on the wedge motif.
- **Falsifiable predictions:** gradcheck max error `<1e-5` at `c=-0.3,0,±1e-6,+0.3`;
  general-two-point continuity at `|c|=1e-5`; isotropic scaling preserves log distortion,
  relative error and Spearman exactly with the refitted gamma; real held-out adaptive distortion
  below the c=0 control and SVD32; Stage3 hits `> 2,451`.
- **Decision:** Stage3 hits `> 2,451` (graphwedge) is the mechanism verdict; the offline audit is
  the implementation gate.

## Mechanism (frozen)
Wedge motif of `graphwedge.py`: `A_wedge(u,v)=B_uv(d_u+d_v-2-2t_uv)`, `S=D^{-1/2}A D^{-1/2}`,
`G=S+0.5S²`. `Y⁰` is the frozen #501 wedge `coords` (SVD32, per-column standardized).
Four 8-d blocks; `c_k=tanh(α_k)` (CMAX=1); dynamic scales
`s_k=sqrt(mean_{v∈V}||Y_v^(k)||²+1e-12)` each step; full `exp→Möbius→log` with `s=sqrt(|c|)`
kept in the graph; `torch.where` selects branches without detaching.

- `exp`: `c<-ε` `tanh(sr)/(sr)v`; `c>ε` `tan(s r_eff)/(sr)v`, `r_eff=r/(1+(sr/β)^4)^{1/4}`,
  `β=0.70`; `|c|≤ε` `(1+c r²/3)v`.
- `Möbius`: `((1-2c⟨x,y⟩-c||y||²)x+(1+c||x||²)y)/clamp(1-2c⟨x,y⟩+c²||x||²||y||², min=1e-4)`.
- `log`: `c<-ε` `atanh(clamp(s||w||,max=1-1e-5))/s`; `c>ε` `atan(s||w||)/s`;
  `|c|≤ε` `||w||(1-c||w||²/3)`.
- `D_c(u,v)=sqrt(Σ_k d_k²+1e-12)`. Loss: Huber(δ=0.2) on `log(γD/d_diff)`, anchor
  `λ=1e-2` to `Y⁰`, Adam `lr=1e-2`, 3,000 steps, seed 42, 131,072 pairs (50% local upper-G,
  50% global valid), 20% held out.
- Endpoint: `μ=mean_{v∈V}Y_v`, `σ_iso=sqrt(Σ_v||Y_v-μ||²/(|V|·32))`, `sd=(σ_iso,...,σ_iso)`,
  `coords=(Y-μ)/sd`; masked rows zero. This is distance-preserving up to a global scalar, which
  γ absorbs, and remains compatible with `WedgeTarget`.

## Shapes / boundaries / tolerances
`G` 9922² float64 CSR; `Y` 9922×32; `α,c,s,γ` 4/4/4/scalar; pair arrays `(P,)`.
Zero block norm → scale `1e-6` floor; `d_diff≤1e-9` dropped; positive-curvature denominator
bounded by the guard; masked rows exactly zero. Gradcheck tolerance `1e-5`; isotropic equality
`1e-9`; continuity `1e-4`; target coverage exactly `0.9990929248135456`.

## Paper comparison
Same table as #545: product of constant-curvature spaces (Gu et al. 2019), Poincaré exp/Möbius
(Nickel & Kiela 2017; Ganea et al. 2018), spherical analytic continuation, stress embedding
(Kruskal 1964). The fixes are implementation corrections, not a new mathematical model.

## Independent reference
`curvdiff_reference.py`: law of cosines in the ambient ball/sphere from radial distances and the
angle, never Möbius addition and never importing the production module; agreement `1e-6`.
