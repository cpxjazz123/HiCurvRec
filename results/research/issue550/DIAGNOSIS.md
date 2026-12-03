# Issue #550 diagnosis — three #545 implementation defects before the wedge transfer

## Observed facts (#545, closed, commit `98ba517f96`/`e98b4f40fb`)
- Adaptive `c* = [+0.3243,+0.3413,+0.3251,+0.3207]`; held-out raw log distortion `0.006206`
  vs the c=0 stress refinement `0.004711`; standardized frame `0.061311` vs `0.005446` (10×).
- Stage3 2,259 hits, **L1 first failures 12,979 vs 12,271** (+708), L2/L3 improved but not enough.

## Competing candidate root causes
| id | candidate | evidence | status |
|---|---|---|---|
| RC1 | `float(c.detach())` in `exp_map`/`log_norm` cut `sqrt(|c|)` out of autograd, so the curvature gradient was wrong and drove `c*` to a bad basin. | White-box lines L72/L78/L109/L111 of the #545 module; c=0 control beats adaptive. | UNTESTED before this round; fixed and gradchecked here. |
| RC2 | The `|c|<=1e-5` general-two-point shortcut `nw(1-c nw²/3)` was not the general geodesic and was discontinuous at the band. | #545 code path skipped `exp/mobius`; only affects a tiny curvature band. | Plausible but small; fixed by the full `exp→Mobius→log` chain. |
| RC3 | Static `scales=1.0` plus per-column z-score at the end made the 32-d frame anisotropic; the measured 10× distortion inflation is the direct evidence. | #545 `0.006206 → 0.061311`, relative error `0.0836 → 0.9374`. | SUPPORTED; fixed by dynamic block RMS and one global isotropic sd. |
| RC4 | Curvature itself is not the lever; any free 32-d Euclidean stress refinement dominates. | #545 c=0 wins every mean/median metric. | COMPETING; the fixed full-autograd fit must separate RC1/RC3 from RC4. |

## Low-cost validation
- `torch.autograd.gradcheck` on `block_distance` and the full loss at `c=-0.3,0,±1e-6,+0.3`
  (float64) — the detached-bug mutation is caught by the same check.
- General two-point continuity at `|c|=1e-5`; isotropic-frame distortion equality with the same
  optimal gamma; real wedge target audit against SVD32 and the c=0 control.
- No baseline retraining; the #501 wedge target is reused by hash.

## Six pre-training answers
1. **Problem:** #545's curvature moved to a wrong optimum and the endpoint standardization
   amplified distortion 10×; L1 lost 708 rows.
2. **Evidence:** detached `sqrt(|c|)`; c=0 beats adaptive on all #545 metrics; raw→standardized
   `0.0062→0.0613`.
3. **Mechanism:** the fixes restore the curvature gradient, use the complete geodesic for all
   branches, and make the endpoint scaling a single isotropic scalar (gamma absorbs it), so the
   manifold geometry survives into the target.
4. **Difference:** #545 changed the same target space but its gradient was cut; this round changes
   the implementation, not the research question, and moves to the high-distortion wedge motif
   (`audit_loss 0.2122` vs graphm3 `0.0452`).
5. **Metric:** gradcheck <1e-5; real target adaptive vs c=0/SVD32 held-out distortion; Stage3
   hits `> 2,451` (graphwedge).
6. **If it fails:** separates "implementation defects" (RC1/RC3) from "curvature is not the
   lever" (RC4) — the next round knows whether to abandon curvature or the target-space route.
