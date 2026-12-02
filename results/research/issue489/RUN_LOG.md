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
199,281 undirected motif pairs.

## Provenance and tests

`PROVENANCE.json`: baseline commit `93a12d15`, changed `graphcoord.py`,
`model/layers.py`, `model/model.py`, `train_rqvae.py`; added `graphhier.py`,
`scripts/ddp_smoke.py`, `tests/test_graphhier.py`.
Full suite `40 passed` (`tests.log`); four-rank gloo smoke
`DDP_OK world=4 loss=1.62917697 l1=0.00143892 l2=0.00525994` (`ddp_smoke.log`).

## Next

Four-rank Stage2, layered record, SID gate, Stage3, Stage4, analysis, R2.
