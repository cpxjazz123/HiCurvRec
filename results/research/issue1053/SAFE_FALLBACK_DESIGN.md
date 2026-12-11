# Issue #1053 — safe fallback gate design (no training)

Companion to `V23_HARM_DIAGNOSIS.md`. Prototype: `gate.py`; contract:
`CONTRACT.md`; tests: `tests/test_gate.py`.

## 1. What the diagnosis forbids

The Phase 3 "v23 same-target" runs never applied the kernel (see diagnosis H1),
and the comparison is dominated by graph-regime run divergence (H2). Therefore:

- The observed harm/benefit labels are **not** v23 effects.
- No target-only signal can be *validated* as a safe activation rule from these
  five labels.
- A gate that simply memorizes the five labels would violate the issue's
  "no motif branch / no test-hit tuning" rule.

The design is therefore a **fail-closed precondition gate**, not a learned
classifier. It refuses ON unless three independent conditions hold:

1. **Mechanism participation.** The kernel is imported and its `g>0` target is
   actually used (`mechanism_wired=True`). A no-op or a `g=0` target is OFF.
2. **Graph-regime determinism.** A probe that covers the graph-supervised epochs
   (`RAMP_START_EPOCH=500` onward) passed twice with identical SID/checkpoint
   hashes (`graph_regime_probe_passed=True`). The current 10-epoch probe stops
   before the graph loss starts, so it cannot certify this.
3. **Target conditioning.** The target is inside a pre-registered well-conditioned
   region: `coverage >= 0.50`, `condition_number <= 1.30`,
   `effective_rank >= 30.0`, plus non-zero curvature and gain.

## 2. Gate formula

```
activate = mechanism_wired
           AND graph_regime_probe_passed
           AND finite
           AND curvature_norm >= 1e-12
           AND gain >= 1e-12
           AND coverage >= 0.50
           AND condition_number <= 1.30
           AND effective_rank >= 30.0
```

The decision returns the first failing reason; the default arguments are
`mechanism_wired=False`, `graph_regime_probe_passed=False`, so an unconfigured
call is OFF.

### Threshold sources

| threshold | value | source | tuning risk |
|---|---:|---|---|
| condition number | 1.30 | lies in the archived target gap 1.1809 (m3) / 1.3638 (recip) | small sample; candidate only |
| coverage | 0.50 | majority-support requirement | natural, not tuned |
| effective rank | 30.0 | 94% of rank 32; all five pass | sanity floor, not a selector |
| curvature norm | 1e-12 | zero-curvature must be OFF | structural |
| gain | 1e-12 | zero-gain must be OFF | structural |

The condition threshold is the only data-dependent choice. It is **not** selected
by scanning test hits; it is the midpoint of the observed target-condition gap
and a structural isotropy criterion. It remains unvalidated: the five labels are
invalid (H1) and unstable (H2).

## 3. OFF / ON decision table

### 3.1 Actual Phase 3 archives (mechanism not wired)

`mechanism_wired=False` for every Phase 3 run, because no Phase 3 trainer uses
`GK.TARGET_REL`/`GK.build_target` and every Phase 3 identity has `gain=0`,
`kernel_active=false`.

| motif | kernel imported? | kernel target used? | decision | reason |
|---|---|---|---|---|
| wedge | no | no | OFF | `mechanism_not_wired` |
| m4 | no | no | OFF | `mechanism_not_wired` |
| m3 | no | no | OFF | `mechanism_not_wired` |
| recip | yes (`GK.IDENTITY_REL` only) | no | OFF | `mechanism_not_wired` |
| ffl | no | no | OFF | `mechanism_not_wired` |

### 3.2 Counterfactual: mechanism wired + graph-regime probe passed

This is the decision the gate would make if the next segment fixes the wiring
and the determinism probe. It is a **pre-registration**, not a result.

| motif | coverage | cond | eff rank | decision | reason |
|---|---:|---:|---:|---|---|
| m3 | 0.7914 | 1.1809 | 31.9468 | **ON** | `well_conditioned` |
| ffl | 0.7490 | 1.1675 | 31.9533 | **ON** | `well_conditioned` |
| wedge | 0.9991 | 1.5175 | 31.7095 | OFF | `condition_number_above_max` |
| m4 | 0.9832 | 1.8839 | 31.4158 | OFF | `condition_number_above_max` |
| recip | 0.2068 | 1.3638 | 31.8322 | OFF | `coverage_below_min` |

The counterfactual matches the observed labels {m3, ffl} vs {wedge, m4, recip},
but that match is **not evidence**: the labels were produced by a no-op kernel
and a nondeterministic comparison. It is a hypothesis to test after rewiring.

## 4. OFF path verification plan

1. **Target bitwise.** `off_target` loads the frozen Phase 1 NPZ and returns all
   arrays unchanged. Tests compare every key with `np.array_equal` and compare
   `content_digest` to the archived value. `expected_sha256` verifies the file
   hash before loading.
2. **No arithmetic.** The OFF branch must call the Phase 1 target builder/loss
   directly. `K≡1` is structural: no kernel call, no `* 1.0`, no `+ 0.0`, no
   tolerance-based approximation.
3. **g=0 equivalence.** A g=0 probe must produce the same `target_digest`,
   `raw_unique`, and SID as the Phase 1 baseline. The existing Phase 3 identity
   already shows `target_digest` equal to Phase 1; the next segment must add the
   SID-level check.
4. **Graph-regime probe.** Run the candidate twice for at least
   `RAMP_START_EPOCH + 1` epochs (preferably 2×520) and compare ordered epoch
   losses, SID, and checkpoint tree hashes. The current 2×10 probe is
   insufficient because `graph_weight(epoch)=0` for epoch ≤ 500.
5. **No target mutation.** The target file hash before/after must be unchanged;
   the gate never writes a target.

## 5. ON path requirements

- The trainer must import the kernel and use `GK.TARGET_REL` or call
  `GK.build_target(gain>0)`.
- The target identity must record `gain>0`, `kernel_active=true`, and a target
  digest different from the frozen Phase 1 digest (unless the kernel is exactly
  the identity, in which case OFF is the correct branch).
- The result may be described as a v23 gain only after the graph-regime probe
  passes and the ON/OFF comparison uses the same target lineage and protocol.

## 6. Failure modes

| failure mode | consequence | mitigation |
|---|---|---|
| kernel imported but target not used (the Phase 3 recip pattern) | gate sees `mechanism_wired=False` and refuses ON | explicit `GK.TARGET_REL`/`build_target` check |
| kernel wired but mathematically a no-op | gate's `gain>0` and target-diff checks refuse ON | require a target digest different from Phase 1 |
| nondeterminism after epoch 500 | single-run deltas look like effects | graph-regime probe; no single-run verdicts |
| condition-number rule is fitted to five motifs | false safety | labeled candidate; no promotion without a mechanism-active rerun |
| coverage rule excludes a low-coverage but beneficial motif | false OFF | conservative by design; OFF cannot harm the Euclidean baseline |
| target coords and codebook misaligned in the proxy | misleading L1 change share | proxy is diagnostic only; the trained SID is the authority |
| motif-specific exception requested | violates the issue | no motif names, no lookup, no per-motif constants |

## 7. Next-segment checklist (not executed here)

1. Rewire one candidate: import the kernel, load/call the `g>0` target on the
   **same Phase 1 lineage**, keep `g=0` returning the frozen arrays bitwise.
2. Add a graph-regime determinism probe (2×≥520 epochs) and record the gate.
3. Run the five-motif comparison only after (1) and (2) pass.
4. Re-evaluate the condition-number threshold on the new mechanism-active data;
   do not reuse the Phase 3 labels as ground truth.
5. If the gate is OFF, verify the OFF target/SID bitwise against Phase 1 before
   reporting a negative result.

## 8. Why no motif switch

The gate's inputs are arrays and scalars (`coords`, `valid`, `curvatures`,
`gain`), never a motif name. The prototype source contains no motif string and
the test `test_no_motif_names_in_gate_source` enforces it. A motif table would
reproduce the Phase 3 error: it would encode the label rather than the cause.
