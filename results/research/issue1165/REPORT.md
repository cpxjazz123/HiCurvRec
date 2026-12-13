# Issue #1165 report - v61 valid negative closeout

## Result

`NEGATIVE_VALID` / `V61_PREFIX_LEAK`; v61 is stopped. No rerun, no tuning, no
Stage3 rerank, no Stage4/R2.

- Stage2 `stage2_3a6b5a07bf5543f583b08d8ab3032dce`: 1000 epochs, single GPU,
  `1024×4=4096`, seed 42; G1 `col1=0`, `col2=0`; `stage2_changed=0`;
  export L3 collision `0.185446`, raw 3-token collision `.447490`.
- G2: L1/L2 Jaccard 1.0/1.0; L3 triple Jaccard `0.006189`.
- Stage3 `Dec-14-2026_02-10-21`: 150 epochs, COUNT_ONLY, `n_eval=24,772`;
  L1 `9,411` (-2,193), L2 `2,645` (-1,087), L3 `2,478` (-310), full `1,636`
  (-500), R@10 `.066042`.

## Corrections (documentation only)

- The actual run source includes `53abacb83f` (`v61_export.py` G1 subprocess
  `cwd=REPO_ROOT`) and `0307bf5d16` (`train_rqvae.py` removed unused imports);
  the initial `a41d93291b` label is not a byte-exact run lock. Neither change
  touches the mechanism, `model/*.py` 4/4, or Stage3.
- `V61_HYPOTHESIS.md`/`.json` now state the actual signed weight
  `exp(-eta*kappa)`, not `exp(-eta*|kappa|)`.
- `KMeans random_state=42`: **NOT_AVAILABLE** in the current v61 trainer record.
- `last_collapse_ratio`: **NOT_AVAILABLE**; the v61 trainer does not emit it.
- Stage3 status `launch.compile=true` is a launcher-level field; the trainer
  `stage3_input_config.compile=false` is authoritative. This does not change the
  deterministic COUNT_ONLY result.

## Freeze

v61 and the existing Stage-2 curvature route are frozen. A future Ricci-diffusion
hypothesis must explain why freezing L1/L2 and changing only L3 still caused a
Stage3 first-hop L1 collapse, and it must remain Stage-2-only.
