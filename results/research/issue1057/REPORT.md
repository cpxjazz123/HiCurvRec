# Issue #1057 report — fixture bypass fix and always-ON v23 active trees

## Scope

Mechanism implementation only. No Stage2/SID/Stage3/Stage4 training was run.

## P0: gate fixture rejection

`load_probe_passed` now rejects any receipt with `fixture: true`, in addition to
the existing formal/arm/epochs/ramp/graph-loss checks. The change is present in
the curvature snapshot and all five active trees.

Regression evidence:

- `stage2_RQ-VAE/curvature_5motif/TIGER_2018_graphm3_geokernel_phase3_sametarget_rq/tests/test_gate_fixture_m3.py` → 2 passed
- Each active tree's `tests/test_gate_fixture_<motif>.py` → 10 passed total
- Formal receipt without `fixture` still returns `True`

## P1: five always-ON active trees

| motif | active tree | base Euclidean tree |
|---|---|---|
| m3 | `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_active_rq` | `...graphm3_singlecard_calib_rq` |
| m4 | `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v23_active_rq` | `...graphm4_singlecard_calib_rq` |
| ffl | `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_active_rq` | `...graphffl_singlecard_calib_rq` |
| wedge | `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v23_active_rq` | `...graphwedge_singlecard_calib_rq` |
| recip | `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v23_active_rq` | `...graphrecip_k64_base_rq` |

Each tree was copied from its Euclidean base, then received the kernel/gate
files and trainer wiring. `RESEARCH_ALWAYS_ON = True` makes the research build
use the ON branch; the gate remains available as a deployment-only safety
valve.

Always-ON target identities (`TREE_MANIFEST.json`):

| motif | branch | gain | kernel_active | all_one | target digest != frozen |
|---|---|---:|---|---|---|
| m3 | ON | 0.1609216872 | True | False | True |
| m4 | ON | 0.1163752375 | True | False | True |
| ffl | ON | 0.1980303855 | True | False | True |
| wedge | ON | 0.4050936609 | True | False | True |
| recip | ON | 0.4682784543 | True | False | True |

## Verification

- Active resolver: 5/5 new trees visible through `stage2_trees()`
- Model byte identity: 20/20 files identical to the Euclidean base trees
- Frozen targets: unchanged; SHA values recorded in `TREE_MANIFEST.json`
- Wiring tests: `build_target=GK.build_target` and
  `research_always_on=RESEARCH_ALWAYS_ON` present in every active trainer
- Full active-tree test suites: m3 47, m4 44, ffl 42, wedge 42, recip 67; all passed
- No training was launched

## README

`stage2_RQ-VAE/curvature_5motif/README.md` now states that the directory is an
archived code snapshot, points to the new active trees, and records that the
Phase 3 hit numbers are not v23 evidence (#1053).
