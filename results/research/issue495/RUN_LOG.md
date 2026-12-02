# Issue #495 run log

## Mode

`FROZEN`: candidate mechanism, dedicated tests and issue evidence only.

## Inputs verified

`train.parquet 813b24be…`, `undirected.npz 21307d05…`, `item_ids.npy d425d664…`.

## Mechanism

Candidate `TIGER_2018_graphm4_rq`; `A_□` = de-chorded 4-ring pairs with
`C >= 2`, top-50 per row, max-symmetrised; `S + 0.5 S²`, rank-32 SVD, column
z-score over `d_□ > 0`; 167 masked nodes expected; baseline readout on
`q1+q2+q3`, ramp 0→0.02.

## Next

Build the target, record provenance, run tests and the four-rank smoke, then the
frozen four-rank Stage2, layer record, SID gate, Stage3, Stage4, analysis, R2.

## Target and tests

- `results/research/issue495/motif_sq_coords.npz`, sha256 `adda84ae5a0f52efb3d79d4c8c55a54e70e4a587d4bd98b6be14ac382834d007`,
  digest `b361d94050469a1a…`; valid 9,755 / masked 167; 398,562 undirected motif pairs
  (weight sum 4,222,314); rank 32, seed 42.
- Full suite `38 passed` (`tests.log`); four-rank gloo smoke
  `DDP_OK world=4 loss=1.63077152 coord=0.00829349` (`ddp_smoke.log`).
- `PROVENANCE.json`: baseline commit `3811e054`, changed `graphcoord.py` (declared
  identity) and `train_rqvae.py`; added `graphm4.py`, `graphm4_reference.py`,
  `tests/test_graphm4.py`, `scripts/ddp_smoke.py`.
