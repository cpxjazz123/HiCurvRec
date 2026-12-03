# Issue #570 run log — RicciSignedKernelRQ

## Mode

`FROZEN`; candidate copied from `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`.
The same signed Ricci mechanism was migrated to graphm3 for gate B; model,
graphcoord.py and motif modules remain byte-identical.

## Inputs

- wedge calibration `results/research/issue570/motif_wedge_curvdiff_coords.npz`
  (`287502766f...648d57`), g=`0.4050936609`, `beta_minus=0.6374290586`,
  `beta_plus=0.2677458604`.
- graphm3 calibration `results/research/issue570/motif_tri_curvdiff2_coords.npz`
  (`e8d152d8...b345`), g=`0.1609216872`, `beta_minus=0`, `beta_plus=0.0952247507`.
- wedge target `riccisigned_coords.npz` SHA `eef481f6...f2bf9`.
- graphm3 target `graphm3_riccisigned_coords.npz` SHA `fc6ecb5b...9fb4e`.

## Tests

- wedge: `44 passed`; four-rank smoke `DDP_OK world=4 ...`.
- graphm3: `49 passed`; four-rank smoke `DDP_OK world=4 ...`.

## Gate A (graphwedge)

- Stage2 `stage2_eb01570b7c0a4dc58b6de3f9682a0a36`, exit `0`.
- SID `bdd496020a4fd46162265c2f6c54c4f631eca1de45667f224dafd48d6517b531`;
  collision `0.0364845797`, gate `allow=true`.
- Stage3 generation `Dec-04-2026_00-58-48`: hits **`2,563`**,
  Recall@10 `0.1034635879`, Recall@5 `0.0827950912`.
- Paired: #501 `+112`, #565 `+93`, #567 `+63`, base_rq `+470`, R2 163 `+13`,
  R2 123 `-3`.
- Stage4 `PASS`; R2 `r2:genrec/258/`.

## Gate B (graphm3)

- Stage2 `stage2_47fa6cd5447745d6ac49a2433140c42e`, exit `0`.
- SID `a0d40b91243a789a22ac8af0d264e30aa74b61232100a5d0b21dfc7b2e2612e0`;
  collision `0.0750856682`, gate `allow=true`.
- Stage3 generation `Dec-04-2026_01-24-30`: hits **`2,173`**,
  Recall@10 `0.0877200065`, Recall@5 `0.0708864847`.
- Paired: #488 `-295`, #551 `-116`, multi-scale m3 `-188`, base_rq `+80`,
  R2 163 `-377`, R2 123 `-393`.
- Stage4 `PASS`; R2 `r2:genrec/259/`.

No retry, seed, ablation, permutation, or reference retraining was performed.
