# Issue #509 contract — product H×E×S manifold with relational curvature distillation

## Mechanism

Candidate `stage2_RQ-VAE/TIGER_2018_graphm3_prodcurv_rq` is a file-for-file
copy of `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq` (Euclidean triangle
motif, R2 197). The 3-level residual VQ, KMeans init (`random_state=42`), the
public STE path `q1+q2+q3` and the frozen #488 triangle target are unchanged.

The readout `v = W ẑ + b ∈ R^32` is split into three constant-curvature factors:

$$\mathcal P=\mathbb H^{10}_{c_-}\times\mathbb E^{12}\times\mathbb S^{10}_{c_+},\qquad
c_\pm=0.25\,\sigma(\alpha_\pm)\in(0,0.25),\quad \alpha_\pm(0)=0,$$

with bounded radial compression `φ(u)=R_max·tanh(‖u‖/R_max)·u/(‖u‖+ε)`
(`R_max=2.0`), exponential maps `p_H=exp0^{-c_-}(φ(v_H))`, `p_E=v_E`,
`p_S=exp0^{+c_+}(φ(v_S))`, and geodesic factor distances
`d_H,d_E,d_S` (`curvature.py`, the #507 module, reused unchanged).

On the current batch's valid rows, a deterministic set of `K=32` uniform
offsets `(i, (i+k) mod m)` gives the pairs. Each factor distance is RMS
normalized over the same pairs (`mean d̃_m² = 1`), then

$$\tilde D_{\mathcal P}=\sqrt{w_H\tilde d_H^2+w_E\tilde d_E^2+w_S\tilde d_S^2},\qquad
w=\mathrm{softmax}(\gamma),\ \gamma(0)=0.$$

The frozen motif coordinates are log-radially compressed and RMS normalized on
the same pairs. The graph loss keeps the `graphm3` pointwise term and adds the
relational term:

$$\mathcal L_{graph}=w_{epoch}\Big(\mathrm{Huber}_\delta(W\hat z+b,\ y_{tri})
+\lambda_{rel}\,\mathrm{Huber}_\delta(\tilde D_{\mathcal P}-\tilde D_{motif})\Big),$$

`λ_rel = 1.0`, `δ = 1.0`, epoch ramp 500→1000 to `GRAPH_WEIGHT_MAX = 0.02`.
At `λ_rel = 0` code path, value and gradients are the Euclidean `graphm3` loss
(`< 1e-6`), and the SID stack is the unmodified Euclidean stack either way.

All five geometry parameters `(α_-, α_+, γ_H, γ_E, γ_S)` live in a
`ProductCurv` module outside `DDP(model)`, broadcast at init and gradient
averaged per step exactly like the readout head.

## Targeted root cause

H48: manifold geometry must not enter the VQ assignment metric; it enters only
the readout. H49: bounded curvature and bounded radii make the geometry finite
on the heavy-tailed motif target. H50 vs H51: the relational term must beat
`graphm3`; otherwise the null stands.

## Causal path

Frozen behavior graph → frozen #488 triangle coordinates → mini-batch pairs →
product-manifold distances of the readout → Huber against scale-free target
distances → gradients through `W,b` (readout and STE into the encoder) and
through `(α,γ)`. No manifold term reaches the codebooks' selection metric.

## Falsifiable predictions

- `mean(d̃_m²)=1` for any legal curvature/gate (scale-invariance unit test);
- learned gate prefers H on synthetic negative-curvature distances and S on
  spherical distances;
- `λ_rel=0` reproduces `graphm3` bitwise;
- at the end of training `rel_audit_swap_delta > 0` and bounded;
- paired R@10 versus `graphm3` on the same 24,772 rows; H50 requires ≥ 0
  difference, H50-supporting gain expected from the relational alignment.

## Boundaries

`FROZEN`: candidate mechanism and its dedicated tests only. Single formal run,
seed 42, four cards, 1000 Stage2 epochs, 150 Stage3 epochs, no ablation, no
multi-seed, no baseline retraining (§19g). Stage3/4/archive follow the frozen
protocol.
