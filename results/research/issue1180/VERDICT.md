# Issue #1180 verdict

**NEGATIVE_VALID: V63_EXPORT_COLLISION.**

The single formal Stage-2 run trained 1,000 epochs and failed the required
four-code uniqueness gate: raw unique 5,191/9,922, collision 0.476819, L1
unique 195, L2 unique 233, L3 unique 209. No `item_sids.json` or
`sids_for_hgrec.npy` was produced, so no Stage-3 evaluation was run.

This is the issue's negative-stop condition: the SID export gate failed before
the `L1 >= 11,604` / `full > 2,136` comparison. No second seed, no Stage 3,
Stage 4, R2, replay, rerank or postprocess.
