# Issue #1067 contract - v28 post-hoc L3 calibration run

## Frozen inputs

- v28 tree commit `5c481a22ae03aebbf43ccf424e1cca4bef6b7c25`.
- Phase-1 target `results/research/issue956/graphrecip_k64_base_coords.npz`
  (`e0bb9189...`), content digest `49c1d01c...`.
- v26 SID `62574305873c...` as the L1/L2 reference.

## Transform

For each L2 bucket `B = {(L1,L2)}`, code centroids are the mean Phase-1 target
coordinates of items in `B` carrying each L3 code. For item `i`, context `n_i`
is its weighted graph-neighbour target mean. Choose
`c* = argmin_c ||n_i - centroid(B,c)||`; switch only if
`||n_i - centroid(B,c_i)|| - ||n_i - centroid(B,c*)|| > 0.1 * ||n_i - centroid(B,c_i)||`.
L1/L2 are never changed; `strength=0` returns the v26 tokens bitwise.

## Protocol

- Single-card Stage2: 1000 epochs, global batch 4096, seed 42, no early stop.
- Stage3: 150 epochs, frozen protocol, beam 20, eval interval 5.
- One run; no second seed, no ablation, no Stage4/R2/replay.
