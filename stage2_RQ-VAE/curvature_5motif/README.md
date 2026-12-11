# Curvature 5-motif code snapshots (archived Phase 3 + gated v23)

This directory is a **read-only code snapshot**, not a set of active training
trees. The five Phase 3 same-target originals are archived under
`stage2_RQ-VAE/_archive/`; the files here exist so the five motif implementations
can be compared side by side. The runnable always-ON v23 candidates are the
five `stage2_RQ-VAE/TIGER_2018_*_geokernel_v23_active_rq/` trees created for
issue #1057.

| motif | tree | Stage3 hits@10 | test R@10 | SID sha256 (prefix) |
|---|---|---:|---:|---|
| ffl | `TIGER_2018_graphffl_geokernel_phase3_sametarget_rq` | 1,796 | 0.072501 | `0a404a59…` |
| m3 | `TIGER_2018_graphm3_geokernel_phase3_sametarget_rq` | 1,822 | 0.073551 | `cd6dfe80…` |
| m4 | `TIGER_2018_graphm4_geokernel_phase3_sametarget_rq` | 1,861 | 0.075125 | `f81bd8f6…` |
| recip | `TIGER_2018_graphrecip_geokernel_phase3_sametarget_rq` | 1,802 | 0.072743 | `01c8e0bf…` |
| wedge | `TIGER_2018_graphwedge_geokernel_phase3_sametarget_rq` | 1,937 | 0.078193 | `3376efec…` |

Machine-readable source: `results/research/issue1019/PHASE3_RESULTS.json`
(the `stage3` blocks hold `layer_hits.full`, `recall10`, `test_final` and the
checkpoint/test hashes). The harm diagnosis and gate design are in
`results/research/issue1053/`.

**These Phase 3 numbers are not v23 evidence.** Issue #1053 found that the
phase-three runs were kernel-inactive or run-divergent; they must not be used
as evidence for or against the v23 mechanism. They are retained only as the
archived Phase 3 record.

## What is copied

- The **issue #1054 gated v23 implementation**: `geokernel_v23_<motif>.py`,
  `gate.py`, `gated_target.py`, `probe_harness.py`, and the trainer wiring that
  reads `RESULT_DIR/graph_regime_probe.json` (absent → OFF).
- The **archived Phase 3** same-target trainer, `tests/test_sametarget.py`, the
  Single-card guards, and the `model/` package.
- The copied Phase 3 files are byte-identical to the archived originals except
  `gated_target.py`, which carries the issue #1057 fixture rejection and
  research-always-ON branch.
- No Stage2/SID/Stage3/Stage4 training was run for this copy.

## Important

The runnable always-ON candidates are the five active trees
`stage2_RQ-VAE/TIGER_2018_*_geokernel_v23_active_rq/`; this directory is only a
code snapshot. Running a copied tree would write to
`results/stage2_RQ-VAE/<ARM_NAME>/`, so use the new active trees and their new
result directories instead of these snapshots.

The trainer derives `REPO_ROOT` by searching upward for the
`stage2_RQ-VAE/baseline`, `results`, and
`stage1_GeneEmbedding/output_2018/sentence_t5.npy` markers, so it resolves
correctly from this container. The in-tree pytest files use
`ROOT = TREE.parents[1]`, which assumes the tree sits directly under
`stage2_RQ-VAE/`; in this container that resolves to `stage2_RQ-VAE`, not the
repository root. Run those tests from the active trees (or adjust `ROOT`) when
using the copies.
