# Issue #489 run log

## Mode

`FROZEN`: candidate mechanism, dedicated tests and issue evidence only.

## Inputs verified

`train.parquet 813b24be…`, `undirected.npz 21307d05…`, `item_ids.npy d425d664…`.

## Target

`results/research/issue489/hier_motif_coords.npz`
sha256 `391ba9bf7773c16599f953d7a7a0ce309d060f2aa96ba188d6b51cf9d6ee7b1a`,
content digest `473426342aea339ea66fae747facf751f404635bd41ebb57a4f4dc9942df2fb8`.
Triangle: 7,852 valid / 2,070 masked. De-chorded square: 9,755 valid / 167 masked,
398,562 undirected motif pairs.

## Provenance and tests

`PROVENANCE.json`: baseline commit `93a12d15`, changed `graphcoord.py`,
`model/layers.py`, `model/model.py`, `train_rqvae.py`; added `graphhier.py`,
`scripts/ddp_smoke.py`, `tests/test_graphhier.py`.
Full suite `40 passed` (`tests.log`); four-rank gloo smoke
`DDP_OK world=4 loss=1.62917697 l1=0.00143892 l2=0.00525994` (`ddp_smoke.log`).

## Next

Four-rank Stage2, layered record, SID gate, Stage3, Stage4, analysis, R2.

## Stage2 formal run

- run `stage2_e761ca0070414f8bab7f0418b5a53137`, four ranks, 1024/rank, global 4096,
  1000 epochs, seed 42; wall `51.0 s`; in-memory collision `0.034570`,
  occupancy `253/256/256` (max buckets `141/218/102`).
- SID sha256 `08c37610972714dd524efba6344a669de7488aa93737094ce630212181169edc`;
  exported collision `0.034368`; ramp: hier weight `0.01` at epoch 1000,
  `hier_loss=0.001056`; audits `l1=0.039565` (`swap 6.574e-05`),
  `l2=0.066904` (`swap 5.130e-05`); triangle coverage `0.791373`,
  square coverage `0.983169`.
- SID gate: `allow=true` (collision `0.0344`, quant `0.0851`, rank `6.52`).
- Stage3 launched at `19:48:57`.

## Stage3 and closure

- generation `Dec-02-2026_19-50-12`, 150/150 epochs, four ranks, beam 20;
  `R@5=0.07738575811399968`, `R@10=0.09623768771193282` (2,384 hits).
- paired: vs `base_rq` **+291 (+1.175 pp)**, vs R2 163 `-166 (-0.670 pp)`,
  vs R2 123 `-182 (-0.735 pp)`; first failures `11556/8520/1533/779`;
  conditional `L2|L1=0.3553`, `L3|L2=0.6736`.
- Stage4 `PASS/archive_ready=true/issues=[]`; replay 13/13 PASS; R2 six-piece
  `r2:genrec/198/`.
- Outcome: H13 SUPPORTED, H20 REFUTED; see `VERDICT.md`.
