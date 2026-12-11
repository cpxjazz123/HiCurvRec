# Issue #1053 — v23 Phase 3 harm diagnosis (read-only)

**Scope.** Read-only analysis of archived Phase 1 / Phase 2 / Phase 3 artifacts.
No Stage2, SID, Stage3, Stage4, replay or training was run. `INFRA_MODE = FROZEN`.
Machine-readable companion: `V23_HARM_DIAGNOSIS.json` (same directory).
Producer: `diagnose_v23_harm.py`.

## Headline

The Phase 3 "v23 same-target" runs did **not** apply the v23 kernel.

- All five Phase 3 trainers load the frozen `g=0` Phase 1 target
  (`results/research/issue1016/<motif>_sametarget_coords.npz`), whose arrays and
  `content_digest` are bitwise equal to the Phase 1 frozen target.
- Four of five Phase 3 trainers do not import the kernel at all; the recip trainer
  imports `geokernel_v36_recip` only for `GK.IDENTITY_REL` and still loads the
  `g=0` target. No Phase 3 trainer references `GK.TARGET_REL`, `GK.build_target`
  or `GK.weighted_adjacency`.
- Every Phase 3 identity records `gain=0`, `kernel_active=false`,
  `kernel_weight_all_one=true`.
- The Phase 2 v23 trainers **do** import the kernel and use `GK.TARGET_REL`; the
  Phase 3 implementation dropped that wiring.

Therefore the Phase 3 deltas cannot be attributed to v23. The clean same-target
v23 experiment has not been run.

There is a second, independent invalidation: the comparison is dominated by
run-to-run divergence in the graph-supervised regime.

- The 10-epoch determinism probes of Phase 1 and Phase 3 are **bitwise equal**
  (`first_batch_sha`, `init_sha`, `epoch_loss_sha`, `sid_sha` all match).
- The graph loss is exactly zero before epoch 500 (`RAMP_START_EPOCH=500`), so
  the 10-epoch probe never exercises the graph-supervised path.
- The final Phase 1 vs Phase 3 L1 partitions differ for >99% of items
  (ARI 0.26–0.51); this is not a small perturbation.
- Repeated Phase 1 single-card runs already span 125–301 hits (m3 185, m4 125,
  recip 301, ffl 283; no 3-run wedge span is archived in-repo).

The observed m3/ffl deltas (`+44`, `+27`) are inside those spans; m4/recip
(`−160`, `−334`) are at or just outside them. A single run cannot separate a
mechanism effect from this variance.

## A. Target geometry

Phase 1 = Phase 3 target arrays (bitwise equal). Spectrum computed by SVD of
`coords[valid]`; energy is the standard squared-singular-value fraction.

| motif | valid | coverage | cond | effective rank | top-8 energy | top-30 energy |
|---|---:|---:|---:|---:|---:|---:|
| wedge | 9,913 | 0.9991 | 1.5175 | 31.7095 | 0.2628 | 0.9505 |
| m4 | 9,755 | 0.9832 | 1.8839 | 31.4158 | 0.2678 | 0.9554 |
| m3 | 7,852 | 0.7914 | 1.1809 | 31.9468 | 0.2555 | 0.9433 |
| recip | 2,052 | 0.2068 | 1.3638 | 31.8322 | 0.2591 | 0.9480 |
| ffl | 7,432 | 0.7490 | 1.1675 | 31.9533 | 0.2552 | 0.9431 |

All five targets are nearly isotropic: effective rank 31.4–32.0 of 32, top-8
energy 25.5–26.8%, condition number 1.17–1.88. The target spectra do **not**
show a dominant low-dimensional retrieval subspace.

### Recip claim audit

The archived signoff claims recip has "30 near-degenerate dimensions, 92.29%
energy, only 2 separated directions."

| quantity | archived coords | claim |
|---|---:|---|
| effective rank | 31.8322 | "30" |
| top-30 energy | 0.94804 | "92.29%" |
| dims to reach 92.29% cumulative energy | 30 | 30 |
| condition number | 1.3638 | near-degenerate |
| adjacent gaps > 1.05 / > 1.10 | 2 / 2 | "2 separated directions" |
| top-2 energy | 0.0703 | — |

The 92.29% figure is reachable only as a *cumulative-energy crossing* at 30
dimensions; the first 30 dimensions actually carry 94.80%, and the spectrum is
nearly flat (effective rank 31.83/32, top-2 energy 7.03%). Calling this "30
near-degenerate dimensions" or "2 separated directions" is not supported by the
archived coordinate target. A weak 2-gap count exists (ratios 1.10 and 1.23),
but it does not imply a 2D dominant structure.

**Metric warning.** The prior `issue1025` "top-8 energy" values (0.280–0.667)
are the ratio of summed singular values, not squared energy. The standard top-8
energy is 0.255–0.268 for all five motifs, so that table's "dominant subspace"
contrast is an artifact of the metric.

## B. Curvature and v23 branch

Branch values are computed from each archived calibration NPZ with the exact v23
constants. `amplitude_branch` is the branch the formula *would* take if invoked.

| motif | curvatures | ‖c‖ | negative mass | α | anisotropy | w | gate | abs/norm/local | gain | curvature gain | amplitude branch |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| wedge | (−0.3187, 0.6222, 0.6609, 0.6451) | 2.247 | 0.1418 | 1.0 | 0.2510 | 0.0 | 0.0 | 2.0 / 0.5 / 0.2 | 0.4051 | 0.4051 | affine envelope |
| m4 | (0.0604, 0.3088, 0.0694, 0.5151) | 0.604 | 0.0 | 0.0 | 0.7895 | 1.0 | 0.0 | 0.0 / 0.5 / 1.0 | 0.1164 | 0.0689 | tanh |
| m3 | (0.5917, 0.5433, 0.5109, 0.3813) | 1.089 | 0.0 | 0.0 | 0.1538 | 0.0 | 0.0 | 2.0 / 0.5 / 0.2 | 0.1609 | 0.1609 | balanced rational |
| recip | (−0.9943, −0.9941, 0.4974, 0.1855) | 1.514 | 0.7444 | 7.65e−8 | 0.5159 | 1.0 | 1.0 | 0.0 / 0.5 / 1.0 | 0.4683 | 0.4683 | tanh |
| ffl | (0.6000, 0.3752, 0.6018, 0.2942) | 0.949 | 0.0 | 0.0 | 0.2910 | 1.0 | 0.0 | 0.0 / 0.5 / 1.0 | 0.1980 | 0.1882 | tanh |

Formula branch grouping: m3 balanced; m4/recip/ffl tanh; wedge affine. This
grouping does **not** separate the observed "harm" set {wedge, m4, recip} from
{m3, ffl}: tanh contains both harmful m4/recip and beneficial ffl.

**Actual production branch: `INACTIVE_GAIN_ZERO` for all five.** The Phase 3
trainer never calls the kernel; the target is the frozen Euclidean target. The
branch table above is therefore counterfactual, not an explanation of the Phase 3
numbers.

## C. Target change and L1

### Target change

Phase 3 target vs Phase 1 target: Procrustes residual ≈ `1e−15`, relative norm
change `0`, every array bitwise equal. There is no target change to explain.

The *would-be* kernel target (`issue1025/<motif>_tk.npz`, built at `gain=0.01`)
was not used by Phase 3, but for reference:

| motif | Tk valid | Tk cond | Tk top-8 energy | Procrustes vs P1 | relative norm change |
|---|---:|---:|---:|---:|---:|
| wedge | 9,913 | 1.5210 | 0.2629 | 0.2516 | 0.7701 |
| m4 | 9,754 | 1.8825 | 0.2678 | 0.0413 | 0.5357 |
| m3 | 7,852 | 1.1810 | 0.2555 | 0.0478 | 1.0441 |
| recip | 2,052 | 1.3709 | 0.2594 | 0.2505 | 1.3224 |
| ffl | 6,883 | 1.1294 | 0.2540 | 1.3986 | 1.4278 |

### L1 assignment

Three read-only measures:

| motif | SID L1 index change | SID L1 partition ARI | target-nearest L1 change (proxy) |
|---|---:|---:|---:|
| wedge | 0.9917 | 0.3637 | 0.7458 |
| m4 | 0.9951 | 0.3374 | 0.5233 |
| m3 | 0.9943 | 0.4919 | 0.5723 |
| recip | 0.9973 | 0.2596 | 0.9172 |
| ffl | 0.9908 | 0.5067 | 0.9907 |

The index-change share is dominated by code-index permutation, so ARI is the
relevant partition measure: 0.26–0.51, i.e. the L1 partition genuinely changed.
The target-nearest proxy is only indicative (target coords vs Phase 1 codebook,
not the trained encoder assignment); it shows the would-be kernel target can move
52–99% of L1 nearest codes, but that target was never used.

### Layer hits (Phase 1 trace recomputed vs Phase 3 `layer_hits`)

| motif | P1 L1 | P1 L2 | P1 L3 | P1 full | P3 L1 | P3 L2 | P3 L3 | P3 full | ΔL1 | Δfull |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| wedge | 10,528 | 3,249 | 2,541 | 1,981 | 9,856 | 3,155 | 2,439 | 1,937 | −672 | −44 |
| m4 | 10,360 | 3,345 | 2,527 | 2,021 | 9,700 | 3,113 | 2,372 | 1,861 | −660 | −160 |
| m3 | 10,366 | 3,097 | 2,335 | 1,778 | 10,442 | 3,061 | 2,397 | 1,822 | +76 | +44 |
| recip | 11,604 | 3,732 | 2,788 | 2,136 | 9,849 | 2,884 | 2,274 | 1,802 | −1,755 | −334 |
| ffl | 10,112 | 3,060 | 2,306 | 1,769 | 9,882 | 3,030 | 2,336 | 1,796 | −230 | +27 |

The full-hit differences are driven by L1 survival; the conditional L2|L1 and
L3|L2 changes are small in comparison. Since the target is identical and the
kernel is inactive, these L1 differences are training-run divergence, not a v23
effect.

## D. Hypotheses and distinguishable signals

| id | hypothesis | status | evidence |
|---|---|---|---|
| H1 | The Phase 3 "v23" runs never activated the kernel; the deltas are not v23 effects. | **SUPPORTED** | `gain=0`, `kernel_active=false`; no `GK.TARGET_REL`/`build_target` in Phase 3 trainers; targets bitwise equal to Phase 1; Phase 2 trainers do use `GK.TARGET_REL`. |
| H2 | The graph-supervised phase is not covered by the determinism gate; single-run deltas are dominated by run divergence. | **SUPPORTED** | 10-epoch probes bitwise equal; graph weight 0 before epoch 500; final L1 ARI 0.26–0.51; repeated Phase 1 spans 125–301 hits. |
| H3 | Target degeneracy / a dominant low-dimensional subspace explains the harm. | **REFUTED** for archived coords | Effective rank 31.4–32.0; top-8 energy 25.5–26.8%; recip "30 dimensions / 92.29%" claim not reproduced. |
| H4 | A particular v23 curvature branch (affine / tanh / balanced) causes the harm. | **UNTESTED** | Kernel inactive; branch table is counterfactual. The formula grouping does not separate the observed labels anyway. |
| H5 | L1 assignment instability caused by the kernel explains the harm. | **UNTESTED** | Observed L1 changes are run divergence, not kernel effects; the target-nearest proxy is not the trained assignment. |

### Signal separability (observed labels only)

| signal | separates {wedge,m4,recip} from {m3,ffl}? | values |
|---|---|---|
| condition number | **yes**, gap 1.1809 (m3) / 1.3638 (recip); threshold 1.30 | 1.5175, 1.8839, 1.1809, 1.3638, 1.1675 |
| effective rank | technically yes, margin < 0.12 | 31.7095, 31.4158, 31.9468, 31.8322, 31.9533 |
| top-8 energy | technically yes, margin < 0.004 | 0.2628, 0.2678, 0.2555, 0.2591, 0.2552 |
| coverage | no | 0.9991, 0.9832, 0.7914, 0.2068, 0.7490 |
| negative mass | no | 0.1418, 0.0, 0.0, 0.7444, 0.0 |
| alpha | no | 1.0, 0.0, 0.0, 7.65e−8, 0.0 |
| anisotropy | no | 0.2510, 0.7895, 0.1538, 0.5159, 0.2910 |
| Procrustes vs Phase 1 | no | 0.2516, 0.0413, 0.0478, 0.2505, 1.3986 |
| L1 index change | no | 0.9917, 0.9951, 0.9943, 0.9973, 0.9908 |

The condition number has a real 1.18 vs 1.36 gap and would separate the five
observed labels at a pre-registered 1.30 threshold. But the labels are not
mechanism effects (H1) and are not stable under the graph-regime variance (H2),
so this separation is a **hypothesis for the next segment, not validation of a
safe gate**. The effective-rank and top-8 separations are numerically tiny and
should not be treated as signals.

**Conclusion: no validated target-only safe gate exists from the Phase 3 data.**
A safe design must be fail-closed on three independent preconditions:
(1) the kernel is actually wired and its target is used; (2) the determinism
probe covers the graph-supervised regime; (3) the target is inside a pre-registered
well-conditioned region (candidate: condition number ≤ 1.30 and coverage ≥ 0.50).
See `SAFE_FALLBACK_DESIGN.md`.

## Pre-training six questions (gate design, no training)

1. **What problem?** Phase 3's claimed v23 harm is not attributable to v23
   (H1), and single-run comparisons are unstable in the graph regime (H2).
2. **Evidence?** Wiring audit, `gain=0` identities, bitwise target equality,
   equal 10-epoch probes, 99% L1 index change / ARI 0.26–0.51, 125–301 hit spans.
3. **Why does the gate act on the cause?** It refuses ON unless the kernel is
   actually invoked and the graph regime is deterministically covered, so it
   cannot certify a no-op or a nondeterministic comparison.
4. **Difference from prior gates?** No motif name, no lookup, no per-motif
   constant, no test-hit threshold; OFF returns frozen arrays bitwise.
5. **Decision metric?** Gate decision table, OFF bitwise equality, no motif
   names, and a graph-regime probe; no training in this issue.
6. **If it fails?** The next segment must first rewire the kernel and rerun a
   mechanism-active comparison with a graph-regime determinism probe; the
   condition-number signal is then re-evaluated, not assumed.

## Evidence map

| artifact | path |
|---|---|
| diagnosis JSON | `results/research/issue1053/V23_HARM_DIAGNOSIS.json` |
| producer | `results/research/issue1053/diagnose_v23_harm.py` |
| Phase 3 identities | `results/research/issue1016/*_sametarget_identity.json` |
| Phase 3 results | `results/research/issue1019/PHASE3_RESULTS.json` |
| Phase 1 baselines | `results/research/issue991/BASELINE_BATCH_PHASE1.json`, `PHASE1_RAW.json` |
| Phase 2 contrast | `results/research/issue1004/PHASE2_RESULTS.json` |
| Phase 3 run sources | `results/stage2_RQ-VAE/_runs/<run_id>/<arm>/src/train_rqvae.py` |
| Phase 3 SIDs | `results/stage2_RQ-VAE/<arm>/item_sids.json` |
| Phase 1 SIDs / traces | `results/stage2_RQ-VAE/_runs/<run_id>/<arm>/result/` |
| L1 codebooks (derived) | `results/research/issue1053/codebooks.npz` |

No target, model or training artifact was modified. `model/*.py` remains
byte-identical to the Phase 1 sources (20/20, see `model_zero_diff.json`).
