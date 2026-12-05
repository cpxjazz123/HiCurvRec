# Issue #675 verdict — SphericalCurvQuantRQ

## Acceptance checklist

| ID | Requirement | Actual | Evidence | Verdict |
|---|---|---|---|---|
| C1 | Copy m3 baseline; register source/target; model diff documented | candidate tree, model diff only `layers.py`/`spherical.py`; target unchanged | `PROVENANCE.json` | **PASS** |
| C2 | c=0 end-to-end equality | c=0 selects frozen `VQLayer`; identity maps | tests, `spherical_curvature.json` | **PASS** |
| C3 | exp/log inverse | max error <1e-10 at c>0 | `tests/test_spherical.py` | **PASS** |
| C4 | geodesic symmetry/non-negativity/triangle inequality/antipodal clamp | pass | `tests/test_spherical.py` | **PASS** |
| C5 | codebook radius/maintenance, no NaN/Inf, KMeans projection | pass | `tests/test_spherical.py` | **PASS** |
| C6 | STE gradients encoder + codebook; same-norm topology contrast; DDP | pass | tests, `logs/grad_check.log`, `logs/ddp_smoke.log` | **PASS** |
| C7 | mutation tests ≥5 | 5/5 detected | `tests/test_spherical_mutation.py` | **PASS** |
| C8 | Stage2 frozen recipe; SID audit | `stage2_aabf1a59…`; collision `0.0821407` | completion receipt | **PASS** |
| C9 | Stage3 frozen + same-run trace | `Dec-06-2026_00-37-40`; four shards | `test_final.json`, `decode_trace.npz` | **PASS** |
| C10 | Stage4 PASS; R2 six pieces | PASS, archive_ready, issues=[]; `r2:genrec/360/` | audit + ledger | **PASS** |
| C11 | Report vs 2,367/2,397/#488/base/R2; paired/first-loss/conditionals/ER | reported | `REPORT.md`, `stage3_analysis.json` | **PASS** |
| C12 | ≥2,397 pass; <2,397 fail and continue m3 | **2,397 exactly** | `REPORT.md` | **PASS (literal gate)** |

## Critical caveat

The prescribed curvature map gives **c=0** because the m3 motif graph's mean ORC is **−0.4487002**. At c=0 the quantizer is the frozen Euclidean `VQLayer`; the spherical code path is inactive. Therefore:
- the issue's literal metric gate is met with zero margin;
- the result is **not evidence that spherical quantization works**; the +30 over baseline_ref is within the observed Stage3 run variance and cannot be attributed to the mechanism;
- H1 (positive-curvature spherical gain) is **INCONCLUSIVE**, not supported.

## Hypotheses

| ID | Status | Reason |
|---|---|---|
| H1 positive-ORC spherical gain | **INCONCLUSIVE** | ORC is negative, so c=0; the mechanism was not activated. |
| H2 m3 ORC is not positive under the prescribed measure | **SUPPORTED** | mean −0.4487002; positive share 0.98%. |
| H3 spherical implementation/c=0 equivalence | **RESOLVED** | tests and c=0 frozen path. |
| H4 attribution | **SUPPORTED** | target unchanged; source/identity bound. |

## Closing checks

1. Production code implemented: **yes** (spherical maps + layer, c=0 path).
2. Necessary tests executed: **yes** (53 tests, 5 mutations, grad, DDP, Stage2 smoke).
3. Required training completed: **yes**.
4. Infra boundary respected: **yes** (FROZEN; target/public Infra unchanged).
5. Any executable unfinished task: **no**; the issue-defined metric is met, with the c=0 caveat recorded.

## Knowledge increment

The m3 motif graph does not have positive mean Ollivier–Ricci curvature under the prescribed uniform-neighbour measure. The spherical expert is therefore not activated by its own rule. The 2,397 hit gate is met by a c=0 (baseline) configuration, not by spherical geodesic quantization; do not cite this as evidence for the spherical hypothesis.
