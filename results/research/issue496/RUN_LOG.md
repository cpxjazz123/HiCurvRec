# Issue #496 run log

## Mode

`FROZEN`: candidate mechanism, dedicated tests and issue evidence only.

## Target

`results/research/issue496/motif_tri_sq_coords.npz`
sha256 `c7e5f122e7fbc75d0c07eef110491db03ca0f7cdcda53c79a958bd1a51cbf689`,
digest `a42651cdb67cfd49297c4611ab626e8b83c89d32326e6ff688935fe69e454aee`;
joint valid 9,761 / masked 161; triangle-zero 2,070, square-zero 167.

## Next

Tests, four-rank smoke, frozen Stage2, layer record, SID gate, Stage3, Stage4,
analysis, R2.

## Tests and smoke

- `38`-suite not applicable; the mechanism suite `8 passed` (`tests.log`):
  forest → zero, `K4` → `0.7 S_△`, `C4` → `0.3 S_□`, `C5` → zero, real target
  mask/hash, zero-weight, gradient, reload.
- Four-rank gloo smoke `DDP_OK world=4 loss=1.63077152 coord=0.00829349`
  (`ddp_smoke.log`).
- `PROVENANCE.json`: baseline `e2576a05`, changed `graphcoord.py` (declared
  identity) + `train_rqvae.py`; added `graphm34.py`, smoke, tests.
