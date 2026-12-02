# Issue #511 contract — signed product-manifold Möbius residual quantization (`graphm3_mobiusprod`)

## Mechanism

Candidate `stage2_RQ-VAE/TIGER_2018_graphm3_mobiusprod_rq` copies
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq` file-for-file. The encoder,
decoder, Euclidean tangent VQ layers, KMeans (`random_state=42`), the frozen
#488 triangle target and the pointwise Huber readout are unchanged.

1. **Product manifold**: 4 subspaces of dimension 8, independent signed
   curvatures `c_m = 0.25·tanh(α_m) ∈ (−0.25, 0.25)`, `α(0)=0`.
2. **Bounded compression**:
   `a(c)=sqrt(c²+ε²)−ε` (`ε=10⁻⁴`),
   `ṽ(v;c)=v / sqrt(1 + 1.2·a(c)·‖v‖²)`; `c=0` gives the exact identity and
   `sqrt(|c|)·‖ṽ‖ < 0.913` for every input.
3. **Recurrence** (per subspace): `p_m = exp0^{c_m}(ṽ(z_m))`;
   `u_{1,m}=ṽ(z_m)`;
   `u_{ℓ,m}=log0^{c_m}((−a_{ℓ−1,m}) ⊕_{c_m} p_m)` for `ℓ≥2`;
   Euclidean nearest-codeword and KMeans on the concatenated `u_ℓ ∈ R^32`;
   `q_ℓ = u_ℓ + (e_ℓ−u_ℓ).detach()`;
   `a_{1,m}=exp0^{c_m}(ṽ(q_{1,m}))`, `a_{ℓ,m}=a_{ℓ−1,m} ⊕_{c_m} exp0^{c_m}(ṽ(q_{ℓ,m}))`;
   final `ẑ_m = log0^{c_m}(a_{3,m})`, `ẑ` feeds the decoder and the readout.
4. **Quant-loss gradient isolation**: `quant_loss` is evaluated on the
   same-value residual computed with `c.detach()`; forward numbers are
   identical, gradients reach the encoder and codebooks, `∂quant/∂α = 0`.
5. **Losses**: only content reconstruction plus the frozen pointwise motif
   Huber (`GRAPH_WEIGHT_MAX=0.02`, `δ=1`, ramp 500→1000). No pairwise terms.
6. **Cold ramp and DDP**: epochs ≤ 500 pass the zero curvature tensor (α
   untouched); from 501 the bank's signed curvatures are used. `CurvBank`
   (`α ∈ R^4`) and the readout head live outside `DDP(model)`: broadcast at
   init, gradient all-reduced per step, joint clipping; bank optimizer group
   `lr = 3·LR` under the same schedule.

## Targeted root causes

H48/H52: geometry must not touch the selection metric or compete with the
pointwise loss. H49: all domains bounded by the smooth compression. H54:
`c=0` must be bitwise the Euclidean stack. H55/H56: does the learned mixed
curvature help on the same 24,772 rows?

## Causal path

Frozen behavior graph → frozen #488 triangle coordinates → pointwise Huber on
`W·ẑ+b` and content reconstruction → gradients through the Möbius recurrence
into `ẑ` and into `α`; the VQ assignment sees only tangent-Euclidean vectors.
`quant_loss` cannot see `α`.

## Falsifiable predictions

- at `α=0`: forward, selection, `quant_loss`, `ẑ`, total loss and every
  gradient equal `graphm3` numerically;
- zero quantization error ⇒ `ẑ = ṽ(z)` for any mixed signed curvature
  (`[−0.2, 0, +0.15, −0.05]`);
- `‖z‖=100` and coincident points stay finite with finite gradients;
- `quant_loss.backward()` leaves `α.grad` None/zero while encoder and codebook
  grads are non-zero;
- `recon+graph` backward at `α=0` gives all four `α` finite non-zero grads, and
  synthetic negative/positive Möbius targets move the corresponding `α` in the
  negative/positive direction;
- paired R@10 versus `graphm3`; positive gain triggers the cross-motif stage.

## Boundaries

`FROZEN`; candidate mechanism plus dedicated tests only. Single formal run,
seed 42, four cards, 1000 Stage2 epochs, 150 Stage3 epochs, no ablation, no
multi-seed, no baseline retraining (§19g).
