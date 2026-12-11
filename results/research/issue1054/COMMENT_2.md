## #1054 implementation result — gated v23 wired, micro probe passes

### A. Wiring fixed in all five Phase 3 trees

Each `train_rqvae.py` now calls:

```python
target, gate_identity = GT.build_gated_target(
    frozen_path=...,
    graph=<Phase 1 lineage graph>,
    calibration=GK.load_calibration(),
    build_target=GK.build_target,
    target_cls=...,
    on_target_path=RESULT_DIR / f"on_target.rank{rank}.npz",
    gain=calibration["gain"],
    mechanism_wired=True,
    graph_regime_probe_passed=GT.load_probe_passed(
        RESULT_DIR / "graph_regime_probe.json", ARM_NAME
    ),
)
```

- OFF returns the frozen Phase 1 target and `content_digest` bitwise.
- ON requires `gain>0`, `kernel_active=true`, `kernel_weight_all_one=false`, and
  a digest different from Phase 1.
- The production probe receipt is absent until the next segment, so production
  remains OFF.

**Recip fix:** the Phase 3 recip tree imported `geokernel_v36_recip` (the k=64
Euclidean baseline with forced `gain=0`). It now imports `geokernel_v23_recip`
and uses the undirected Phase 1 k64 lineage; the v23 recip ON identity hashes
were aligned to `GC.GRAPH_SHA256` / `GC.ITEMS_SHA256`.

### B. Gate

Five byte-identical `gate.py` copies (`330b79430b93ced0c8fdfadcb70b5f87abcc2677525b87548b8c1c6cb0f5e0a3`).
Default OFF. The `wiring_probe.json` decisions match #1053:

| motif | decision | reason |
|---|---|---|
| m3 | ON | `well_conditioned` |
| ffl | ON | `well_conditioned` |
| wedge | OFF | `condition_number_above_max` |
| m4 | OFF | `condition_number_above_max` |
| recip | OFF | `coverage_below_min` |

For all five, the direct kernel build (`GK.build_target(gain>0)`) produces a
target with `gain>0`, `kernel_active=true`, `kernel_weight_all_one=false`, and a
digest different from Phase 1. OFF is bitwise Phase 1 for all five.

### C. Graph-regime probe harness

`probe_harness.py` runs a caller-supplied epoch function twice, comparing ordered
losses, graph losses, SID hash and checkpoint tree hash. The micro self-test uses
`ramp_start_epoch=0`, 2 epochs, synthetic data, and confirms `graph_loss_seen=true`.
The micro receipt is deliberately rejected by `load_probe_passed` for production
(`epochs < 520` and `ramp_start_epoch != 500`). The formal 2×≥520 probe is **not**
run in this issue.

### D. Verification

- `pytest results/research/issue1054/tests -q` → **18 passed**.
- `wiring_probe.py` → exit 0; five-motif ON/OFF evidence.
- CPU gloo `world_size=4` + CUDA 2-step smoke → exit 0.
- Candidate model DDP smoke (`scripts/ddp_smoke.py`) → `DDP_OK world=4`.
- `model/*.py` **20/20**; 5 Phase 1 and 5 Phase 3 g=0 targets unchanged.
- No formal Stage2/SID/Stage3/Stage4.

Evidence: `results/research/issue1054/{wiring_probe.json,artifact_sha256.json,model_zero_diff.json,target_sha.json,smoke_gated.json,pytest.log,RUN_LOG.md,DIAGNOSIS.md,CONTRACT.md,VERDICT.md}`.
