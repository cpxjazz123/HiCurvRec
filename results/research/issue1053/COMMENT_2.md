## #1053 diagnosis result — the Phase 3 "v23 harm" is not a v23 effect

### Root cause 1 (primary): the kernel was never active

- All five Phase 3 candidates load the frozen `g=0` Phase 1 target
  (`results/research/issue1016/<motif>_sametarget_coords.npz`); the arrays are
  **bitwise equal** to the Phase 1 targets (5/5).
- Every Phase 3 identity records `gain=0`, `kernel_active=false`,
  `kernel_weight_all_one=true`.
- Four Phase 3 trainers do not import the kernel at all. The recip trainer
  imports `geokernel_v36_recip` only for `GK.IDENTITY_REL` and still loads the
  `g=0` target. **No Phase 3 trainer uses `GK.TARGET_REL` or `GK.build_target`.**
- The Phase 2 v23 trainers *do* use `GK.TARGET_REL`, so the contrast is real.

**Consequence:** the Phase 3 deltas cannot be attributed to v23. The clean
same-target v23 experiment has not been run.

### Root cause 2 (secondary): graph-regime run divergence

- Phase 1 and Phase 3 10-epoch determinism probes are **bitwise equal**
  (`first_batch_sha`, `init_sha`, `epoch_loss_sha`, `sid_sha`).
- The graph loss is zero before epoch 500 (`RAMP_START_EPOCH=500`), so the
  10-epoch probe never exercises the graph-supervised path.
- Final Phase 1 vs Phase 3 L1 partitions differ for >99% of item indices
  (ARI 0.26–0.51); repeated Phase 1 runs already span 125–301 hits
  (m3 185, m4 125, recip 301, ffl 283; no 3-run wedge span archived).

The observed deltas (`m3 +44`, `ffl +27`, `wedge −44`, `m4 −160`, `recip −334`)
are inside or at the edge of that variance. A single run cannot separate a
mechanism effect.

### Target geometry

All five targets are nearly isotropic: effective rank 31.4–32.0 of 32, top-8
energy 25.5–26.8%, condition number 1.17–1.88. The recip claim "30
near-degenerate dimensions / 92.29% energy / 2 separated directions" is **not
reproduced** on the archived coords: top-30 energy is 94.80%, effective rank
31.83, top-2 energy 7.03%; 92.29% is only a cumulative-energy crossing at 30
dimensions.

### Gate design

No validated target-only safe gate exists from these labels. The design is
fail-closed on three independent preconditions:

1. mechanism participation (`GK.TARGET_REL`/`build_target` and `gain>0`);
2. a determinism probe covering the graph-supervised regime (epoch ≥ 500);
3. target conditioning: `coverage ≥ 0.50`, `condition_number ≤ 1.30`,
   `effective_rank ≥ 30`.

Actual Phase 3 archives: **all five OFF** (`mechanism_not_wired`).
Counterfactual if wired + graph probe passes: m3/ffl ON; wedge/m4 OFF by
condition number; recip OFF by coverage. This is a pre-registration, not a
validated safety guarantee.

### Verification

- `python3 results/research/issue1053/diagnose_v23_harm.py` → exit 0.
- `python3 -m pytest results/research/issue1053/tests/test_gate.py -q` →
  **13 passed**.
- `model/*.py` **20/20** byte-identical; 10 reused targets unchanged.
- No Stage2/SID/Stage3/Stage4/training.

Evidence: `results/research/issue1053/V23_HARM_DIAGNOSIS.md` / `.json`,
`SAFE_FALLBACK_DESIGN.md`, `gate.py`, `CONTRACT.md`, `MUTATIONS.md`,
`MODULE_CHECKS.json`, `INFRA.md`.
