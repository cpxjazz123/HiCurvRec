# Issue #538 run log — GyroIsoEncRQ

## Mode
`FROZEN`: only the final encoder projection changes; `RQLayer`, decoder, linear head,
full-code Huber and SID protocol stay as in #488.

## Candidate
`stage2_RQ-VAE/TIGER_2018_graphm3_gyroisoenc_rq`, copied from
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`. PROVENANCE `changed_vs_baseline` =
`model/model.py`, `scripts/ddp_smoke.py`, `train_rqvae.py`; `model/layers.py` and the
decoder are byte-identical.

## Mechanism
`encoder.mlp[-1]` is an energy-preserving `GyroIsoLinear(128→32)`:
per-sample 4-block RMS normalisation `s_i`, curved output `u_curv`, exact rescaling
`z = b + (||u_euc||/||u_curv||) u_curv`. No tau calibration. `c=0` uses the Taylor
branch (allclose linear, alpha gradient alive); `cold_curvature=True` is bitwise
`F.linear`; `saved_curvatures`/`curvature_bank` persist for the frozen export path.

## Tests
- `python3.9 -m pytest tests -q` -> 47 passed.
- Four-rank gloo smoke:
  `ENC_MOVED=True CURV_MOVED=True DDP_OK world=4 loss=1.62972105
  head_diff=0 curv_diff=0 energy_ratio=1.00000000`.

## Dispatch
Pending `stage2_start`.

## Stage2 (single formal run)
- `stage2_d48559133c554bfebd047bc611203c59`, exit 0, four ranks, 1000 epochs.
- collision 0.072465; l1/l2/l3 unique 240/256/256; max buckets 154/295/104.
- curvatures -0.0368 / -0.0159 / -0.0232 / +0.0147.
- geometry: radius_rms 1.0 (max 1.0000001), part_norm_max 1.374, angle_max 0.2032
  rad, energy ratio 1.0 (min 0.99999982, max 1.00000012).
- audit_loss 0.044944, swap delta 6.34e-05; export manifest `differing_items=0`
  (45 rotated items rewritten from the checkpoint); rank diffs 0.
- SID sha `78baaee02cbb3375...`; layered record `l1_hard_er = 13.2636`.
- SID gate: collision 0.0723, quant_error 0.0598 (from #537's 0.0926), rank 4.06.

## Stage3
- Generation `Dec-03-2026_13-14-54`: `test_R@10 = 0.09619731955433554` (2,383 hits),
  `test_R@5 = 0.07750686259`.
- Paired: graphm3 -85, gyrocurv2 +3, #537 +7, r2_163 -167, r2_123 -183.
- First failures L1/L2/L3/4th = 12,610 / 7,794 / 1,132 / 853; L2|L1 0.3592,
  L3|L2 0.7408.

## Stage4
- PASS, `archive_ready=true`, `issues=[]` (`audit_20261203T022546Z.json`).

## Archive
- `r2:genrec/237/`, 49 files, exit 0; ledger 252 entries.
