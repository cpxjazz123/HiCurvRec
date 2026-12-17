# V46 Diagnostic Report: Independent Validation Multi-Scale Reference Geometry

## Scope and boundary

- Diagnostic-only round: **no formal Stage2 or Stage3 training was started**.
- Independent reference source: `results/stage0_build_parquet_2018/valid.parquet`
  (`sha256=c6d90d58435f0eac148ce88588de80557becaa8c6413859a67eed0a7c7d7180d`), 24,772 validation rows.
- Reference construction uses only validation next-item transitions: consecutive pairs inside each
  `history` plus each `history[-1] -> target` pair. Total transitions 156,609; unique anchors
  9,913; unique next items 9,916; reference-supported items 9,913.
- `test.parquet` was not used. Training-fusion events were not used to construct or evaluate the reference.
- Reproducible script: `results/research/motifgraphsid/diagnose_v46_reference_geometry.py`.
- Machine-readable output: `results/research/motifgraphsid/V46_DIAGNOSTIC_REFERENCE_GEOMETRY.json`
  (`sha256=b4a86f3b912c0fbaf6c4ca927760f2d02fa2d42c88f8475d135d54b7f08f6c08`; repeated run identical).
- Internal deterministic self-test passed at start of each run (distance/neighbor/rank invariants).
- Candidates compared: `v3`, `v38`, `v41`, `v43`, `v44`, `v45`; common valid + reference-supported items = 9,885.

## Reference groups

- Each item row is its validation next-item distribution (IDF-weighted transition counts, row L2 normalized).
- Reference neighbor ranking is cosine similarity over these rows, excluding self.
- Multi-scale reference groups are top-k neighbor sets for `k ∈ {5, 10, 20, 50, 100}` among the 9,885 common items.
- All candidate target neighbor overlaps/Spearman scores use the same 9,885 common items and same reference sets.

## Target geometry and independent-reference agreement

| candidate | effective rank | norm mean/std | mean pairwise cos | ref overlap@10 | ref overlap@100 | ref Spearman | builder val top10 | stage2 L1 pos hit | stage2 L3 coll | stage3 R@5 | stage3 R@10 | stage3 NDCG@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v3 | 25.314 | 1.0 / 3.39e-8 | 0.11472 | 0.11847 | 0.07370 | 0.04715 | n/a | 0.19203 | 0.04435 | 0.083643 | 0.104109 | 0.075952 |
| v38 | 25.917 | 1.0 / 3.41e-8 | 0.03646 | 0.11788 | 0.07308 | 0.05789 | 0.095845 | 0.11683 | 0.02792 | 0.084248 | 0.104796 | 0.078136 |
| v41 | 24.600 | 1.0 / 3.40e-8 | 0.03660 | 0.11751 | 0.07351 | 0.05690 | 0.096047 | 0.13023 | 0.03346 | 0.084733 | 0.106168 | 0.077928 |
| v43 | 24.875 | 1.0 / 3.33e-8 | 0.03102 | 0.11805 | 0.07395 | 0.05828 | 0.096492 | 0.11779 | 0.02943 | 0.080615 | 0.101163 | 0.075336 |
| v44 | 21.645 | 1.0 / 3.33e-8 | 0.04948 | 0.11627 | 0.07229 | 0.05128 | 0.094348 | 0.15102 | 0.03739 | 0.083078 | 0.103020 | 0.076176 |
| v45 | 24.608 | 1.0 / 3.34e-8 | 0.03618 | 0.11747 | 0.07333 | 0.05699 | 0.096775 | 0.12050 | 0.03628 | 0.081907 | 0.101728 | 0.074840 |

### Geometry findings

1. All valid target coordinates lie on a **fixed unit tangent shell**: norm mean ~1.0, std ≈ 3.3e-8,
   radial origin distance has no meaningful variance. Target differences are purely angular.
2. For all candidates, the c=1 Lorentz hyperbolic distance and Euclidean chord-squared distance induce
   the same neighbor rankings on the unit shell: neighbor overlap = **1.0** at k=5/10/20/50/100,
   pairwise Spearman = **0.9999999999997**. The hyperbolic branch is order-equivalent to Euclidean
   angular ranking at the target-neighborhood level.
3. Hyperbolic outer/inner reference-branch ratios are slightly *smaller* than squared-Euclidean
   ratios (median h/e = 1.007–1.011 / 1.018–1.025), consistent with normalized hyperbolic distance
   compressing extreme angular pairs rather than expanding branches on the unit shell.
4. Independent validation reference agreement is low and nearly flat across all six candidates:
   overlap@10 0.1163–0.1185, overlap@100 0.0723–0.0740, per-item Spearman 0.047–0.058. v41 (best
   Stage3 R@10) is not distinguished from v3/v38/v43/v45 on these reference metrics.
5. Cross-candidate top-10 target neighbor overlaps: v41–v45 = **0.9314**, v41–v43 = **0.8985**,
   v41–v38 = **0.7414**, v41–v3 = **0.4674**, v41–v44 = **0.6175**. Thus v41 and v45 are nearly
   the same angular target neighborhoods yet differ by -0.444pp Stage3 R@10.

## Stage2 RQ-VAE / Stage3 layer-hit coupling (exploratory n=6)

Rank correlations from `stage2_stage3_coupling.spearman_rho`:

| target | strong/candidate predictors | rho | n |
|---|---|---:|---:|
| stage3 R@10 | stage3_layer_hits_full | +1.0000 | 6 (definitional) |
| stage3 R@10 | stage3_layer_hits_L3 | +0.7714 | 6 |
| stage3 R@10 | target_norm_std | +0.7714 | 6 (numerical noise, std ~1e-8) |
| stage3 R@10 | stage3_layer_hits_L1 | +0.5429 | 6 |
| stage3 R@10 | target_mean_pairwise_cosine | +0.5429 | 6 |
| stage3 R@10 | target_builder_validation_top10 | -0.5000 | 5 |
| stage3 R@10 | stage2_l1_positive_hit_rate | +0.1429 | 6 |
| stage3 R@10 | target_effective_rank | +0.0857 | 6 |
| stage3 R@10 | target_reference_overlap_at_10 | +0.0286 | 6 |
| stage3 NDCG@10 | stage3_layer_hits_L3 / full | +0.8286 | 6 |
| stage3 NDCG@10 | target_builder_validation_top10 | -0.7000 | 5 |
| stage3 NDCG@10 | target_effective_rank | +0.1429 | 6 |
| stage3 NDCG@10 | stage2_l1_positive_hit_rate | -0.1429 | 6 |

Observations:
- `stage3_layer_hits_full == R@10 * n_eval` by definition (tautological rho=1).
- v3 has the highest Stage2 L1 positive-hit rate (0.1920) but lower Stage3 R@10 than v41; v41's
  advantage cannot be attributed to higher Stage2 L1 hit or target reference overlap.
- Higher target builder validation top10 hits correlate negatively (small n, exploratory) with
  Stage3 metrics across v41/v43/v44/v45/v38; v45 has highest builder val top10 and low Stage3.
- No stable target geometry predictor accounts for v41's R@10/R@5 gain; angular neighborhood
  differences of ~0.07–0.10 top-10 overlap produce ~0.3–0.5pp Stage3 shifts, consistent with
  RQ-VAE/SID quantization sensitivity rather than smooth target-quality ordering.

## Decision

- Keep v41 as R@5/R@10 best (0.084733 / 0.106168) and v38 as NDCG best (0.071521 / 0.078136).
- Stop pursuing further Euclidean-teacher/target micro-variants (v42/v43/v45 all failed to beat v41).
- The diagnostic shows the current dual-geometry hyperbolic branch operates entirely on a unit shell
  where hyperbolic vs Euclidean neighbor ordering is identical. The next lowest-risk hyperbolic
  hypothesis (specified in `HYPERBOLIC_MECHANISM_v47.md`) keeps v41's exported unit angular target,
  Euclidean CE, and attention-weighted reverse consensus unchanged, and introduces deterministic
  **attention-entropy radial depth only in the detached stop-gradient Lorentz prototype catalog**:
  broad/uniform attention rows remain near radius 1, concentrated/specialized rows extend toward
  radius 2 (`r_j = 2 - H_norm(a_j)`), giving the hyperbolic distance actual radial hierarchy without
  new learned radial parameters or target-scale readout changes.
