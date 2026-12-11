# Issue #1072 contract - v31 Phase-1 trigram-prior L3 calibration

## Frozen inputs

- v26 tree (L1/L2 path, Phase-1 target `49c1d01c...`).
- Prior: frozen Phase-1 SID `results/stage2_RQ-VAE/TIGER_2018_graphrecip_k64_base_rq/item_sids.json`
  (sha `3b605418...`); trigram counts are read-only.

## Transform

- Candidate set is the v28 target-centroid proposal set (264 on v26).
- Deterministic order: `(-improvement, item_index)`.
- Reject when `prior_count(new_trigram) < prior_count(old_trigram)`.
- Otherwise reject when the v26 collision budget `0.04585768998185846` would be exceeded.
- L1/L2 never change; `strength=0` returns the base tokens bitwise.
