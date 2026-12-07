# Issue #853 CONTRACT — RQ-VAE alignment-side L1 diagnosis + five-motif v23 summary (no training)

- issue: #853
- body sha256: ce721658bf7488e6d7dfc044a2f26b8d4c23f8d11a4e535d2814447936213e5a
- locked repo SHA: c6e19f501c4262879541e435628074ddcea571ac
- INFRA_MODE: **FROZEN** (no edits to tools/, stage3_T5Train/, assets/; new tree only if a legal
  v25 candidate is justified: stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v25_rq/)
- training: **NONE** — no Stage2/SID export/Stage3/Stage4

## Acceptance (verbatim → testable)

C1. DIAGNOSIS.md/DIAGNOSIS.json: quantitative train_rqvae.py-side gradient/alignment conclusion +
    five-motif v23 complete summary (exact dir, Git SHA, target SHA, SID SHA, Stage2/3 metrics,
    Stage4 audit id, R2 dir, paired-test summary).
C2. If v25: copy from stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq, per-file SHA-256,
    model/*.py zero-diff, full pytest, 4-rank gloo DDP smoke, red-proof capture.
C3. Evidence in results/research/issue853/; close for white-box review.

## Scope

- stage2_RQ-VAE/**/train_rqvae.py: graph_coordinate_loss, build_readout, GRAPH_WEIGHT_MAX,
  RAMP_START_EPOCH, curvdiff regularization; per-level gradient shares from graph vs recon loss
  on the frozen checkpoints (forward/backward only, no optimizer step).
