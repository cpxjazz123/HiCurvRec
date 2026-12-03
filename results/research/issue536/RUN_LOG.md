# Issue #536 run log — RicciFlowRQ

## Mode
`FROZEN`: mechanism + dedicated tests only; the `#488 graphm3` backbone, linear readout,
full-code supervision, SID export and launch path are reused byte-for-byte.

## Candidate
`stage2_RQ-VAE/TIGER_2018_graphm3_ricciflow_rq`, copied file-for-file from
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`. `model/` is byte-identical
(PROVENANCE `changed_vs_baseline` = `graphcoord.py`, `train_rqvae.py` only).

## Target
`results/research/issue536/motif_tri_ricciflow_coords.npz`
sha256 `4eb317fc5de10651e13439fb67a13c5bf4df3c6ac3f32c462fe4524704ba84dc`,
content digest `92573924814bbc0704eac42308074d4104969b89a3276fc2633ffea739da77a5`.
The issue text names `results/research/issue535/...`; #535 is the reproduction issue, so
the evidence lives under this issue's directory and the deviation is recorded here.

| quantity | value |
|---|---|
| gamma_raw / gamma* | -0.646870 / **-0.609544** |
| kappa median / min / max | -1.5482 / -1.9459 / +1.5 |
| positive / negative edge share | 0.00455 / 0.99492 |
| multiplier range | e^-0.914 … e^+1.187 (inside [e^-3, e^3]) |
| valid / masked | 7,852 / 2,070 (coverage 0.7913727, identical to #488) |
| heavy-tail RMS/median before | 1514.0 / 156.4 / 191.4 / 113.3 |
| heavy-tail RMS/median after | 1426.6 / 361.1 / 110.9 / 148.8 |
| effective rank before / after | 28.54 / 30.60 |
| subspace cosine vs #488 | median 0.9985, mean 0.9256, min 0.0023 |

## Tests
- `python3.9 -m pytest tests -q` -> 48 passed.
- Four-rank gloo smoke: `DDP_OK world=4 loss=1.63077152 coord=0.00829349
  head_max_rank_diff=0.0`.

## Dispatch
Pending `stage2_start`.
