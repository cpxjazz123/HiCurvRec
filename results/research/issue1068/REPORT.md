# Issue #1068 report - v29 budgeted L3 calibration (no training)

## Implemented

`stage2_RQ-VAE/TIGER_2018_graphrecip_v29_l3discrim_rq` (new ARM), copied from
v28. `v29_l3discrim.py` reuses the v28 target-centroid proposals but accepts a
switch only inside the v26 collision budget and the base trigram-frequency cap.
`model/*.py` is unchanged (4 files).

## Measured on the v26 SID

- proposals 264; accepted **55**; rejected by collision budget **209**; rejected by cap 0.
- collision before/after **0.04585768998185846 / 0.04585768998185846**.
- max trigram before/after **13 / 13**; unique trigrams **9,467**.
- L1/L2 prefix equality **100%**; g=0 tokens bitwise v26.
- export-load smoke: `V29RQVAE` loads the v26 checkpoint and reproduces identity
  `bf0804744821582829b06f9d`.

## Boundaries

No Stage2/SID/Stage3/Stage4/R2 run. Tests: **92 passed** in 37.7 s.
