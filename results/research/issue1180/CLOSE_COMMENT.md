## #1180 result: NEGATIVE_VALID (export collision)

The single formal v63 CLCS Stage-2 run completed **1,000 epochs** on the visible
single GPU and failed the required four-code uniqueness gate:

- raw unique `5,191 / 9,922`
- raw collision `0.476819`
- L1 `195` unique / max bucket `1,161`
- L2 `233` unique / max bucket `707`
- L3 `209` unique / max bucket `873`
- terminal error: `v63 cell-locked SID extension failed to make item codes unique`

No `item_sids.json` / `sids_for_hgrec.npy` was written, so no Stage-3, Stage-4
or R2 run followed. This is a negative valid result, not an infrastructure
failure; the next hypothesis is a capacity-aware L1/L2 prefix allocation or a
fixed per-cell suffix reservation (no tuning, no per-motif switch).

Evidence: `results/research/issue1180/` and immutable run
`results/stage2_RQ-VAE/_runs/stage2_93bd8c735c2842d68e795cf0799e273f/`.
