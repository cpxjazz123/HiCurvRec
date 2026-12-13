## #1184 closeout

- Aligned issue1181-1184 `STATUS.json`, reports, run logs and `.txt` evidence to
  one canonical set: full `98 passed in 42.05s`, targeted `23 passed in 38.26s`,
  receipt `4 passed in 0.15s`.
- Corrected historical issue1180 to `training=true, stage2=true` (1,000-epoch
  Stage-2 run with export failure); historical metrics unchanged.
- Added negative fail-closed tests for missing git metadata, workspace commit
  mismatch and source snapshot mismatch.
- No training, Stage2 launch, Stage3/4/R2, replay, rerank or postprocess.
