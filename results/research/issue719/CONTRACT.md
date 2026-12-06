# Issue #719 contract — frozen graphrecip baseline calibration

## Mode

`FROZEN`. The frozen tree
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq` is copied byte-for-byte into
three immutable `_runs/issue719_baseline_r{1,2,3}/.../src` snapshots for
isolation. The baseline tree itself is never modified. The issue grants a
one-issue exception for exactly these three baseline repetitions; all other
candidates keep the single-run protocol.

## Why

`#716`'s 2,115 is 47 below the single-run `S(recip)=2,162`; the frozen recip
baseline (`baseline_ref=2,132`) was never calibrated by repeated same-config
runs. A 47-hit gap is below the 50-hit calibration threshold used by ffl/m3.

## Procedure

1. Verify every baseline source file against the R2 206 ledger (prefix stripped);
   any mismatch stops before a GPU run.
2. Build three isolated run workspaces with the same frozen source, target,
   seed, four ranks, 1000 epochs, and run the existing `launcher.launch`.
3. For each run: SID metrics, Stage3 150 epochs/beam 20, Stage4 audit, R2.
4. New `baseline_ref(recip)` = maximum of the three test hit counts.
   New `S(recip)` = `baseline_ref(recip) + 30`.
5. Re-evaluate `#716` (2,115) and record `#710` (2,105) for reference.
6. If `#716 >= new S`, create the stage-two common-analysis Issue; else create
   the next recip expert mechanism Issue.

## Acceptance

- Three complete runs with distinct run IDs, SIDs, checkpoints, Stage3
  generations, Stage4 PASS and R2 entries.
- Baseline range `min/median/max`, raw #500=2,132 disclosed but excluded from
  the range.
- New baseline and S threshold stated in the closing comment.
- No mechanism/input/target changes, no seed changes, no candidate retraining.
