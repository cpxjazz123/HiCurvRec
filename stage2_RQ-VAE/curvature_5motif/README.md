# Curvature 5-motif candidates (Phase 3 same-target v23 + gated v23)

This directory is a convenience copy of the five active Phase 3 same-target
candidates. The active originals remain directly under `stage2_RQ-VAE/` and are
the trees used by the formal runs; this folder exists so the five motif codes can
be read and compared side by side.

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

## What is copied

- The **issue #1054 gated v23 implementation**: `geokernel_v23_<motif>.py`,
  `gate.py`, `gated_target.py`, `probe_harness.py`, and the trainer wiring that
  reads `RESULT_DIR/graph_regime_probe.json` (absent → OFF).
- The Phase 3 same-target trainer, `tests/test_sametarget.py`, the Single-card
  guards, and the `model/` package.
- Every file is byte-identical to the corresponding active tree (verified with
  `diff -rq --exclude=__pycache__ --exclude='*.pyc' --exclude='.pytest_cache'`).
- No Stage2/SID/Stage3/Stage4 training was run for this copy.

## Important

Running a copied tree writes to `results/stage2_RQ-VAE/<ARM_NAME>/` — the same
result directory as the active Phase 3 tree. For a new run, create a new
candidate tree/ARM name; do not overwrite the Phase 3 evidence.

The trainer derives `REPO_ROOT` by searching upward for the
`stage2_RQ-VAE/baseline`, `results`, and
`stage1_GeneEmbedding/output_2018/sentence_t5.npy` markers, so it resolves
correctly from this container. The in-tree pytest files use
`ROOT = TREE.parents[1]`, which assumes the tree sits directly under
`stage2_RQ-VAE/`; in this container that resolves to `stage2_RQ-VAE`, not the
repository root. Run those tests from the active trees (or adjust `ROOT`) when
using the copies.
