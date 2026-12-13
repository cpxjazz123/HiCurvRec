# Issue #1150 contract - v60c polarity/SHA/P0 repair (no training)

**INFRA_MODE = FROZEN.** No Stage2/SID/Stage3/Stage4/R2 training; no Stage3
rerank; no tuning.

## Fixes required

1. Readout polarity is `non_absorbable_ratio = ||Delta - W*r|| / ||Delta||`.
   Gate is `non_absorbable_ratio >= 0.10`; `INERT_READOUT` only if `< 0.10`.
   Store both the first-minibatch and the first-1,024-valid-item estimate in
   one authoritative JSON.
2. Compute `(I-P0_C)` projection in float64; require `P0Delta <= 1e-12`.
   Record the checkpoint SHA relation: `d4b70223...` (e470 Phase-1 SID
   `221404d6...`) is distinct from the 5d6f/`47f0ab77...` prefix checkpoint.
3. Re-run all **12** tests and save `12 passed`; recompute every
   `MODULE_CHECKS.json` SHA from the final files. Keep one authoritative
   precheck JSON (issue copy identical).

## Frozen mechanism

`model/*.py` 4/4 = `euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq/model`.
L1 is frozen against SID `221404d6...`; the readout sees only `r=z-q1`.

## Acceptance

- readout first-minibatch and 1024-item non-absorbable ratios both recorded;
  gate uses the first minibatch and passes `>=0.10`.
- `P0Delta <=1e-12`; L1 mismatches 0; model 4/4.
- 12 tests pass; hashes all match; no contradictory JSON.
- no training.
