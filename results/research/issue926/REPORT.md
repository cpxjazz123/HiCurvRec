# Issue #926 — CoST raw level-0 collapse (OPEN, not accepted)

## Status

**The issue remains OPEN.** Its own condition says a Stage2 with continuing raw
level-0 shrinkage must stay open and be fixed at the model level. That condition
is not met: the assignment-level fix keeps the exported table at 64/64/64, but
the model's raw first-level choice still collapses.

## Metadata verification

- `git rev-parse 91d77d5b071d:stage2_RQ-VAE/reproduce/TIGER_2018_cost3_rq` =
  `72e7859d2a0dd7291c310ac49628b4be8dc93660` (matches the issue).
- Config SHA-256 at that commit = `74e8de6146ca7ceac093280a9a4fab21012258dd11a73312068309db1254dc7b`.
- `audit_ten.py` at the pinned tree: CoST **ALIGNED**, evidence
  `91d77d5b071d__74e8de6146ca__issue920.json`.

## Raw vs assigned occupancy (final valid run)

Run `stage2_e82c7179a3414316aad582ef5e98dedc` (1000 epochs; the final run also
includes the Stage4 four-column export contract fix):

| level | raw model codes | assigned/exported codes | raw perplexity | raw K_eff |
|---|---|---|---|---|
| L0 | **4 / 64** | 64 / 64 | **2.666** | **2.449** |
| L1 | 42 / 64 | 64 / 64 | — | — |
| L2 | 51 / 64 | 64 / 64 | — | — |

Raw L0 counts are `[4000, 36, 0, …, 1090, …, 4796]`; the model selects only
four first-level codes. The exported table reaches 64/64/64 only because
`_dedupe_triples` fills unused level-0 codes during assignment. This is exactly
the distinction the issue forbids hiding.

The final Stage3 result of that run was `test_R@10 = 0.092403`, Stage4 PASS and
R2 `449`, but those do not make the raw model occupancy acceptable for #926.
The current checkpoint does not log raw occupancy per epoch; the trend required
for epoch >= 200 is therefore missing, which is a second unmet requirement.

## Attempted model-level fixes (rejected)

Both were tested on 50-epoch controls and reverted; neither is in `main`.

1. **Full k-means reinitialisation of the shared table** when a level-0 row died.
   Raw L0 stayed 64, but quantisation loss diverged from ~0.1 to `5.5e5` in
   50 epochs because latent-scale rows do not cover the residual levels.
2. **Partial dead-row re-seeding** from latent samples, including clearing Adam
   moments for the changed rows. Raw L0 stayed 64 early, then the same
   quantisation divergence appeared (`~5.5e3` at epoch 50).

Root cause: the candidate shares one 64x96 table across all residual levels.
Any model-level L0 diversity repair changes the same rows that the residual
levels need; the resulting quantisation gradient drives the encoder and table
apart. A stable fix must address the shared-table/level interaction, not just
the assignment or a periodic reset.

## What is in `main`

The unstable reset code was reverted. `train_rqvae.py` now records raw per-level
occupancy on every train row (`raw_l0_active`, `raw_l1_active`,
`raw_l2_active`) without mutating the table. The assignment-level
anti-starvation and the four-column Stage4 export remain.

## Next required step (before closing #926)

Design a model-level anti-collapse that is stable under the shared 64x96 table
(e.g. a residual-aware codebook usage mechanism or a table decomposition that
does not inject latent-scale rows into residual levels), run the 50-epoch
control, then the full 1000-epoch Stage2 with raw occupancy logged from epoch
200 onward, Stage3, Stage4 and R2. Until then #926 must not be closed.
