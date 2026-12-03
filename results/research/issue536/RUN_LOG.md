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

## Stage2 (single formal run)
- `stage2_cd7d982db6be409fb8584a022c8c8fdf`, exit 0, four ranks, 1000 epochs.
- SID sha256 `bfd981a4866cdb6fb76687aec59d084347b2f986ba7537e68e4f61487e40fabf`.
- collision 0.078815; l1/l2/l3 unique 233/255/256; max buckets 183/285/98.
- audit_loss 0.040647, audit_swap_delta 6.51e-05; coverage 0.7913727.
- layered record: `l1_hard_er = 13.5116`, positive hit rate 0.09442, negative hit
  probability 0.00699, conditional enrichment 1.8474 bits.
- SID gate: collision 0.0785 < 0.40, quant_error 0.0588, effective rank 3.87.

## Stage3
- Generation `Dec-03-2026_11-26-54`, four ranks, 150 epochs, seed 42, beam 20:
  `test_R@10 = 0.09199903116421766` (2,279 hits), `test_R@5 = 0.07391409656`.
- Paired on the same 24,772 rows: graphm3 -189, gyrocurv2 -101, r2_163 -271, r2_123 -287.
- First failures L1/L2/L3/4th = 12,892 / 7,830 / 985 / 786; conditional L2|L1 0.3409,
  L3|L2 0.7568.

## Stage4
- PASS, `archive_ready=true`, `issues=[]` (`audit_20261203T003750Z.json`).

## Archive
- `upload_stage3.py` -> `r2:genrec/234/`, 49 files, exit 0; ledger 249 entries.
