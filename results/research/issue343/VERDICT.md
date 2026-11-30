# Issue #343 — VERDICT

Single-candidate mechanism experiment (the #342 configuration with the behavior-contrast weight at
75 % of its plateau, fixed start→end). 2018 only, seed 42, Stage2 1000 epochs, frozen Stage3.
INFRA_MODE `FROZEN` (plus the owner-requested compile-cache investigation recorded separately).

## C1 — the controlled intervention

`DIFF_343.json`: only `train_rqvae.py` (ARM_NAME/ARM_VARIANT/BEHAVIOR_WEIGHT_MAX 0.15/
`behavior_weight` constant), `midpoint.py` (the per-issue target-file lookup) and the new test file
changed; every other file byte-identical to the #342 real-target candidate. The target file sha
`6d8df625…` identical. The training metrics show `behavior_weight` = 0.150 in every epoch.

## C2/C3 — the pre-training gate and the training records

The behavior-weight tests (0.15 = 0.75 × 0.20, every epoch), the native constants, the midpoint
suite (12) and mutation suite (6): all pass. The baseline-inherited geometry test failures are
pre-existing (verified in the frozen baseline itself) and recorded in `INFRA_FAULTS.md`.
The machine smoke passed (entry collision 0.0397; the behaviour graph N/A). The training metrics
record the behavior/auxiliary gradient statistics (`aux_scale`≈1e-3 → the 10 % cap binding), the
collisions (final 0.0423), and the quantisation error (0.0970; effective rank 8.33, a diagnostic
warning).

## C4 — post-training

| arm | MAE pre-quant | MAE post-quant | corr pre/post | P_L1 / N_L1L2 / C_full |
|---|---|---|---|---|
| frozen baseline | 1.0795 | 1.0753 | 0.0479 / 0.0552 | 0.1480 / 0.0532 / 0 |
| midpt75 (this) | 1.7694 | 1.6306 | 0.0481 / 0.0536 | 0.1728 / 0.0530 / 0 |
| midpoint (#342, ref) | 1.3913 | 1.3268 | 0.0481 / 0.0546 | 0.2057 / 0.0563 / 0 |

The intervention is verified; the held-out graph alignment is **worse** than #342's and the baseline's
scale-matched value; the SID L1 same-prefix retention (0.1728) sits between #342 (0.2057) and the
baseline (0.1480).

## C5 — the frozen baseline and protocol comparability

The frozen beh_rq/dcb baseline: generation `Nov-29-2026_19-23-18`, SID `a4aae887…`, Stage2 run
`stage2_dcb68899…`, checkpoint `94f5e9e2…`, R@10 0.103585; protocol 150 epochs / beam 20 / seed 42
— identical to the candidate's. No baseline retraining.

## C6 — the primary metric (pre-registered)

The candidate's DDP generation `Nov-30-2026_16-50-04` (R@10 0.097610) vs the frozen baseline
(0.103585): the user-paired Δ = **−0.005974**, net −148 hits (636 candidate-only, 784
baseline-only), the user-block bootstrap 95 % CI **[−0.008882, −0.002907]** — the lower bound is
negative, so the pre-registered rule **fails**. The candidate is significantly **below** the
baseline. The single-GPU re-evaluation reproduces the level (0.097449; trace rank_mismatches 0).

## C7 — the stepwise reconciliation (the reproducible traces)

| stage | midpt75 | baseline |
|---|---|---|
| true L1 in beam | 0.6901 | 0.5109 |
| true L2 in beam | 0.1563 | 0.1737 |
| true L3 in beam | 0.1255 | 0.1335 |
| full SID in final | 0.1189 | 0.1247 |
| item Top-10 | 0.0974 | 0.1036 |
| first drop step1/step2 | 7,676 / 13,225 | 8,232 / 12,319 (baseline trace) |

The candidate keeps the true L1 more often but its **conditional L2 given the L1 is lower**
(0.226 vs 0.340), which carries the final gap.

## C8 — conclusion

- **Implementation**: the single change is real and verified; everything else identical.
- **Activation**: the behavior weight is 0.150 every epoch; the auxiliary fires under the 10 % cap.
- **Geometry alignment**: worse than #342's and the baseline's; the behavior reduction did not
  improve the held-out midpoint fit.
- **SID**: the L3 collision 0.0424 (best of the three arms), the L1 retention 0.1728.
- **Recommendation**: the candidate is significantly below the frozen baseline (Δ −0.0060
  [−0.0089, −0.0029]); the behavior-weight reduction at this fixed 0.75 level does not help.
  As the issue states, the attribution between the behavior reduction and the auxiliary is not
  separable; the joint configuration is refuted against the baseline at this protocol.

## Closing checks (§6.4)

1. Production code implemented: the candidate tree + the module; the smoke + the full run. **Yes**
2. Tests executed: the mechanism suites pass; the baseline-inherited geometry failures are
   pre-existing and recorded. **Yes**
3. Training completed: the Stage2 1000-epoch run + the Stage3 frozen-protocol run. **Yes**
4. Infra boundary: FROZEN respected (only the candidate tree + `results/research/issue343/`); the
   compile-cache observation recorded, no public file modified. **Yes**
5. Remaining executable tasks: none within the issue scope. **No**
