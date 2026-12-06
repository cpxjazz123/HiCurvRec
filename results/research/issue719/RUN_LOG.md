# Issue #719 run log

- Mode: `FROZEN`; explicit issue exception for exactly three frozen-baseline
  reruns, all other candidates remain single-run.
- Baseline critical files and target match R2 206. `tests/test_graphrecip.py`
  differs from the R2 source tarball (recorded); no trainer/model/target byte
  differs, so the run is admitted.
- r1 Stage2: `issue719_baseline_r1`, isolated `_runs` workspace, frozen source
  snapshot, 1000/1000, exit 0. SID `608d38cc…`; L3 collision 0.0474703;
  `l1_hard_er` 18.3348.
- r1 Stage3: `TIGER_2018_graphrecip_rq` (baseline arm), 150 epochs/beam 20,
  running.
- r1 Stage3 `Dec-06-2026_12-13-46`: hits **2,104**, R@10 0.0849346036;
  Stage4 PASS (`audit_20261206T012139Z`), R2 `r2:genrec/376/`.
- r2 Stage2: `issue719_baseline_r2`, exit 0, SID `7d9e797d…`, collision
  0.0466640, `l1_hard_er` 18.1968. Stage3 `Dec-06-2026_12-26-55` launched
  with 4 ranks / global batch 4096 at 12:26 and completed 150/150 at 12:34;
  hits **2,227**, R@10 0.0898998870, Stage4 PASS
  (`audit_20261206T013422Z`), R2 `r2:genrec/377/`.
- An intermediate status probe at 12:28 reported `exited_incomplete` after
  epoch 30 because the launcher PID had disappeared; the training child kept
  writing through epoch 150, and the final `test_final.json` is present.
- Current Slurm job `63798460` exposes one A100 to `nvidia-smi` in this
  shell. A single-card Stage3 is not the same protocol (global train batch
  1024 vs 4096), so r2 was not restarted on one card.
- r3: a single-card Stage2 probe was started, then stopped before the first
  optimizer step when `train_start` reported `world_size=1`,
  `global_batch_size=1024`; that workspace was removed. A later
  `issue719_baseline_r3b` workspace was created at 12:35 but produced no
  training output and has no `item_sids.json`. Fresh `r3` remains pending
  until four A100 cards are visible.
- r1 is complete and archived as `r2:genrec/376/`; r2 is archived as
  `r2:genrec/377/`.
