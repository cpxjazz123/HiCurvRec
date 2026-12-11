# Issue #1053 verdict

**Verdict: COMPLETED (read-only diagnosis + gate design).** No training was
allowed or run. The Phase 3 "v23 harm" premise is not supported: the kernel was
never active, and the comparison is dominated by graph-regime run divergence.

## Acceptance table

| id | issue requirement | actual result | evidence | verdict |
|---|---|---|---|---|
| C1 | Diagnosis covers 5 motifs, numbers complete, at least one distinguishable signal (or explicitly "none"). | 5/5 motifs; target geometry, branch values, target change, L1, layer hits; condition number separates the observed labels but is explicitly not validated. | `V23_HARM_DIAGNOSIS.md` / `.json` | **PASS** |
| C2 | Safe gate design has pre-registered thresholds and an OFF/ON table; OFF is bitwise Euclidean. | Thresholds in `CONTRACT.md` §4; actual all-OFF and counterfactual table in `SAFE_FALLBACK_DESIGN.md` §3; OFF bitwise test for all five. | `SAFE_FALLBACK_DESIGN.md`, `gate.py`, `test_off_target_bitwise_all_five` | **PASS** |
| C3 | No motif names / per-motif switches; no test-hit tuning. | `gate.py` has no motif string; decision uses only arrays/scalars; thresholds documented as structural/calibration statistics, with the condition rule labeled unvalidated. | `test_no_motif_names_in_gate_source`, `CONTRACT.md` §4 | **PASS** |
| C4 | Read-only scripts/unit tests pass; `model/*.py` 20/20; target unchanged. | Diagnostic exit 0; **13 passed**; model **20/20**; 10 reused targets bitwise unchanged. | `pytest_gate.log`, `diagnose.log`, `model_zero_diff.json`, `INFRA.md` | **PASS** |
| C5 | No Stage2/SID/Stage3/Stage4/training. | No such command run; all numbers from archived artifacts. | `RUN_LOG.md`, `PROGRESS.json` | **PASS** |
| C6 | Evidence under `results/research/issue1053/`; close awaiting white-box review. | All deliverables in that directory. | directory listing | **PASS** |

## Root cause and knowledge increment

1. **Wiring regression (primary).** Phase 3 same-target candidates load the
   frozen `g=0` Phase 1 target. Four trainers do not import the kernel; the recip
   trainer imports it only for `GK.IDENTITY_REL`. No Phase 3 trainer uses
   `GK.TARGET_REL` or `GK.build_target`. Every Phase 3 identity records
   `gain=0`, `kernel_active=false`, `kernel_weight_all_one=true`. The Phase 2
   trainers *do* use `GK.TARGET_REL`, so the contrast is real.
2. **Graph-regime nondeterminism (secondary).** Phase 1 and Phase 3 10-epoch
   probes are bitwise equal, but the final L1 partitions differ for >99% of items
   (ARI 0.26–0.51). The graph loss is zero before epoch 500, so the 10-epoch gate
   never exercises it. Repeated Phase 1 runs span 125–301 hits; the observed
   m3/ffl deltas are inside those spans, m4/recip at or just outside.
3. **Target geometry claim refuted.** All five targets are nearly isotropic
   (effective rank 31.4–32.0, top-8 energy 25.5–26.8%). The recip "30
   near-degenerate dimensions / 92.29% energy / 2 separated directions" claim is
   not reproduced on the archived coordinates; 92.29% is only a cumulative-energy
   crossing at 30 dimensions, and the first 30 carry 94.80%.
4. **No validated target-only safe gate.** The condition number has a real gap
   (1.18 vs 1.36) that separates the observed labels, but the labels are invalid
   (H1) and unstable (H2). The design therefore requires three independent
   preconditions: mechanism participation, graph-regime determinism, and target
   conditioning. The condition-number rule is a pre-registration for the next
   segment, not a safety guarantee.

## Closure checks (§6.4)

| question | answer | evidence |
|---|---|---|
| All production code implemented? | **Yes** — `gate.py` is a real prototype, not a stub; diagnosis scripts are executable. | `gate.py`, `diagnose_v23_harm.py` |
| All necessary tests executed? | **Yes** — 13 passed, exit 0; diagnostic exit 0; model 20/20. | `pytest_gate.log`, `diagnose.log`, `model_zero_diff.json` |
| All specified training completed? | **N/A / Yes** — the issue explicitly forbids training; no training was specified. | issue body, `RUN_LOG.md` |
| Infra boundary respected? | **Yes** — `FROZEN`; public hashes start = end; assets referenced only. | `INFRA.md` |
| Any executable unfinished task? | **No** within this issue's scope; the next mechanism-active segment is a new issue. | `PROGRESS.json` |

## Deliverable hashes

| artifact | sha256 |
|---|---|
| `V23_HARM_DIAGNOSIS.json` | `1e3e5cd0e279ba966e93ba0716a401657d47cda1efdd1a224dd72bc692e11299` |
| `V23_HARM_DIAGNOSIS.md` | `f0390452df105f46b72c3f64bb3b5396a75dcee9d0a09e64829b951a969ffe31` |
| `SAFE_FALLBACK_DESIGN.md` | `ab922e96459d23c90eb46ef7a5008e86805715cb726773edaeef70ac97f661a2` |
| `gate.py` | `330b79430b93ced0c8fdfadcb70b5f87abcc2677525b87548b8c1c6cb0f5e0a3` |
| `gate_reference.py` | `5dfdb2946c5e2a4ff8ccc8b82af893feb01434c4063ea96a5c225495d802a8d2` |
| `tests/test_gate.py` | `a6d2479d399dbd5195447df4aca83672b88225b4de896dfbb3963d8335ea059b` |
| `CONTRACT.md` | `a09a89298f16eeb3bde3894a97f0853318e32e32fd2881805b6a245c63950ec7` |
| `MUTATIONS.md` | `1fc3c5286b4546456325ed54fa2fcc39c13b2806d7d8df934035192aa3f5db70` |
| `MODULE_CHECKS.json` | `0fb1440bfa75d3a5f3862982d50d702c7d1c92600f7325e9dd903f1a9ebe82cb` |
| `model_zero_diff.json` | `007cc7991c354d991823a0d258f85d30001ac6c47123272d06898e94791b5a71` |

## Boundary statement

No Stage2, SID, Stage3, Stage4, R2, replay or training was run. No public
component was modified. The Phase 3 result cannot be cited as evidence for or
against the v23 kernel; a mechanism-active same-target run with a graph-regime
determinism probe is required next.
