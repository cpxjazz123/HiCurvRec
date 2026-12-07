# PAPER SECTION DRAFT — K_geo v23 (method, results, boundary analysis)

*Generated from the frozen evidence in issues 855/857/858; every number below is machine-readable in `MAIN_TABLES.json`, `FORMULA_PARAMS.json` and `VERIFY_V23.json`.*

## 1. Method

We place a single curvature-driven kernel on the motif adjacency `A` of each of the five motifs; the operator is shared across motifs and differs only through the frozen manifold calibration.
With `D = diag(row-sum(A))`, the normalised operator is `S = D^{-1/2} A D^{-1/2}` for the four undirected motifs and `S = D^{-1/2} A` for the directed FFL motif; the diffusion matrix is `G = S + 0.5 S^2` with an explicit zero diagonal. Four block distances `b_k` (8-dimensional hyperbolic/spherical blocks) and their medians `sigma_k` define the score

```
alpha = rho exp(-(rho-1)^2),  rho = sum(-c)_+ / sum|c|
gate  = 1 - exp(-max(rho-1,0)^2)
w     = clip((std|c|/mean|c| - 0.265)/0.02, 0, 1)
s_abs    = 1 - (||b||/scale)^2,  scale = (1-alpha) q50 + alpha q25   # of ||b||
s_global = 1 - mean((b/sigma)^2)
w_local  = (1-alpha) c/sum|c| + alpha |c|/sum|c|
score    = 2(1-gate)(1-w) s_abs + 0.5 s_global + [(1-w)(0.2+0.8 gate)+w] s_local
```

The amplitude uses alpha-weighted centring, the balanced cap `0.40509366/gain`, and the frozen asymmetric envelope; the kernel is `K = exp(gain * clip(||c||/||c_ref||,0,1) * amp)`. Three properties are enforced: (i) zero curvature returns `K ≡ 1` exactly; (ii) `K` is positive and finite with explicit zero diagonals and symmetric undirected weights; (iii) there is no motif branch, no lookup table and no `K_- * K_+` product.

The single shared implementation reproduces every arm's kernel weights bit-identically (max abs error 0.0) and every frozen kernel distribution exactly; the rebuilt coordinates match the frozen targets with Procrustes 2.42e-08–2.52e-08.

## 2. Main results

| motif | baseline | Δ | Stage-1 | Δ | base_rq Δ | R2 163 Δ | R2 123 Δ | hits@10 | R@10 | R@5 | NDCG@10 | win/loss |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| wedge | 2451 | +46.00 | 2611 | -114 | +404 | -53 | -69 | 2497 | 0.100799 | 0.080656 | 0.073361 | 508/462 |
| m4 | 2306 | +66.00 | 2404 | -32 | +279 | -178 | -194 | 2372 | 0.095753 | 0.077709 | 0.072294 | 454/388 |
| m3 | 2301.33 | +112.67 | 2366 | +48 | +321 | -136 | -152 | 2414 | 0.097449 | 0.077345 | 0.071436 | 443/396 |
| recip | 2234.33 | +54.67 | 2282 | +7 | +196 | -261 | -277 | 2289 | 0.092403 | 0.074600 | 0.068187 | 504/319 |
| ffl | 2279.00 | +13.00 | 2321 | -29 | +199 | -258 | -274 | 2292 | 0.092524 | 0.075044 | 0.069756 | 415/430 |

All five arms beat their frozen Euclidean baselines (+46, +66, +112.67, +54.67, +13.00 hits for wedge/m4/m3/recip/ffl) and were audited PASS with `archive_ready=true` before the six-piece R2 upload; the 20 `model/*.py` files are byte-identical to their graphcoord baselines.

The first-loss decomposition shows where the gains sit: deep structure is uniformly strong (L3|L2 0.647–0.812) while the L1 first-loss stays between 12,292 and 13,600 across motifs, i.e. the bottleneck is motif-invariant and does not track the target geometry.

## 3. Pareto and alignment analysis

The operator side was refined through #830 (legal frontier v21), #834 (signed local block weights, v22) and #839 (balanced-branch centring, v23); #849 then tested the remaining operator space and refuted all five hypotheses — a single SECOND_ORDER cannot improve all five motifs, row/one-sided normalisation collapses L1 separation by 30–83%, whitening is an algebraic identity, and target-space L1 separability does not predict the Stage3 L1 first-loss.

#853 audited the RQ-VAE alignment side on the frozen checkpoints and refuted H1–H6: the graph gradient on the encoder is 12.7–69.7× the reconstruction gradient (0.25–1.39× after the frozen weight and ramp) and conflicts with it (cosine −0.36…−0.96); the STE detaches every codebook (exactly zero graph gradient); the L1 prefix already carries 76–93% of the cumulative target R²; and a model-free prefix loss has zero encoder gradient. Consequently v23 is the legal Pareto frontier under the three hard constraints, and the L1 bottleneck lies outside the frozen mechanism surface.

## 4. Reproducibility statement

One shared implementation (`issue855/verify_reference.py`) reproduces the five frozen targets; all five Stage2/Stage3/Stage4 chains and R2 archives are cross-checked in `issue855/LEDGER_CROSSCHECK.json` (`PASS`), the paper tables are rendered and numerically proofread in `issue858` (4 tests), and the complete index is `issue859/FINAL_AUDIT_INDEX.json`.
