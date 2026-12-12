# Issue #1103 report - v40 cancellation

The v40 capacity direction is cancelled: codebooks are fixed at 256/256/256, so
L1=512 is protocol-invalid.  Stage2 `stage2_f69fc37c970947efb1c748681f2c5b36`
completed but is historical only; Stage3 was terminated with no final
`test_final`.  It must not be used as 5/5 evidence or rerun.

Current valid positives: edge-weight 0/5; capacity invalid; **0/5**.  The 5/5
campaign is paused.  Next work must be a different non-parameter high-level
hypothesis with a new first-stage implementation and white-box review.  No
Stage2/SID/Stage3/Stage4/R2 in this issue.
