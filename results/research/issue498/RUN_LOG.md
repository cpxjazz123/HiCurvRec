# Issue #498 run log

## Mode

`FROZEN`: candidate mechanism, dedicated tests and issue evidence only.

## Target

`results/research/issue498/motif_ffl_coords.npz`
sha256 `35653c7341109bd0fd29c92e6aa0483aa3bc2d81631f216a6ea415b93bfa8126`;
digest `930bd7477e973a12…`; valid 7,432 / masked 2,490; 118,942 directed edges,
68,017 motif undirected edges, 265,123 FFLs.

## Next

Tests, four-rank smoke, frozen Stage2, layer record, SID gate, Stage3, Stage4,
analysis, R2.

## Tests and smoke

- Mechanism suite `7 passed` (`tests.log`): directed 3-cycle → zero, transitive
  triangle → unit edges, forest/V → zero, real target mask/hash, zero-weight,
  gradient, reload.
- Four-rank gloo smoke `DDP_OK world=4 loss=1.63077152 coord=0.00829349`
  (`ddp_smoke.log`).
- `PROVENANCE.json`: baseline `56eb2328`, changed `graphcoord.py` (declared
  identity) + `train_rqvae.py`; added `graphffl.py`, smoke, tests.
