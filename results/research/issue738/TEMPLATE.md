# Unified adaptive curvature kernel — executable common template

## Frozen equation
For a motif edge `(u,v)` and its four product-manifold block distances `d_k(u,v)`:

```
r_k       = d_k(u,v) / sigma_k,        sigma_k = Q0.50(d_k over motif edges)
E(u,v)    = sum_{k=1..4} c_k * (1 - r_k^2)
K(u,v)    = exp( g * alpha * tanh(E(u,v)) )
A'_{uv}   = A_{uv} * K(u,v)
```

with `alpha = 1.0` fixed. `c_k` are the fitted signed block curvatures and `g` is the held-out relative distortion gain; neither is derived from graph curvature.

Reference implementation: `unified_template.py` (`unified_kernel`, `kernel_adjacency`); executable tests: `test_template.py`.

## Required properties

1. **Mixed curvature.** Positive blocks contribute `c_k(1-r_k^2)`: near edges (`r<1`) enhance, far edges (`r>1`) damp. Negative blocks have the opposite sign and contribute the complementary cross-subspace weight. The sum is one signed energy, not a product of two independently tuned kernels.
2. **All-positive curvature.** Every block is a local-cohesion term; no sign cancellation or collapse. Near edges are enhanced and far edges are damped in a magnitude-weighted order.
3. **Zero curvature.** If `c=0` or `g=0`, `E=0` and `K=1` exactly (machine-checked in `test_template.py`).
4. **Bounded and positive.** `tanh(E) ∈ [-1,1]`, hence `K ∈ [exp(-gα), exp(+gα)]` and `K>0`.
5. **No graph curvature.** `c`, `sigma`, and `g` come from the motif's frozen manifold calibration and edge geometry only.

## Specializations / degradation

| target behavior | specialization |
|---|---|
| #734 per-block signed kernel | exact: `alpha=1`, `c` free-sign, `sigma_k=Q50(d_k)`, `K=exp(g tanh(Σ c_k(1-r_k²)))` |
| #729 grouped unified kernel | exact two-group case: `grouped_v1_kernel(d_-, d_+, σ_-, σ_+, g, alpha=0.5)` with `E=r_-²-r_+²` |
| #730 radial envelope | **not included**: the extra `-γ(Σr²-2)` term is a separate radial penalty, rejected by #734 audit |
| #732 two-scale | **not included**: the Q25/Q50 average is a two-scale variant, not the single frozen energy |
| #579/#604/#663 double-kernel experts | legacy motif-specific products (`K_hyp*K_sph`, optional Jaccard damping, #604 orth head); preserved as stage-one evidence, not claimed algebraically equal to the template |
| zero-curvature/`g=0` | `K≡1`, target equals `graphrecip.build_arrays` for the zero path |

## Stage-three zero-hand-modification protocol

- **One formula** for all four undirected motifs: `unified_template.unified_kernel`, `alpha=1.0`, four blocks, `sigma_k=Q50(d_k)`.
- Per-motif **only inputs** may differ: adjacency construction (`graphwedge`/`graphm4`/`graphm3`/`graphrecip`), the frozen `c`/`g` calibration, and the block-distance function. No motif-name branch is allowed in the template.
- Shared frozen slots: `Rank=32`, `SEED=42`, `SECOND_ORDER=0.5`, explicit zero-diagonal diffusion, Stage2 admission collision `<0.4`, `model/*.py` byte-identical.
- **First validation motif: `graphwedge`**, acceptance `hits > 2,451` (`baseline_ref`); then `graphm4` (`>2,306`), `graphm3` (`>2,301.33`), `graphrecip` (`>2,234.33`).
- No retuning, no seed sweep, no ablation; each motif's `c`/`g` is read from its frozen calibration, not selected against test scores.
