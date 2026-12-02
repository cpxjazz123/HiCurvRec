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

## Stage2 formal run

- run `stage2_d949cf8561db459182a65a16aeeae25c`, four ranks, 1024/rank, global
  4096, 1000 epochs, seed 42; wall 49.5 s; in-memory collision `0.036283`,
  occupancy `249/256/256` (max buckets `144/206/112`).
- SID sha256 `ebdab66cd0bff53a888083e353f37f92e63690c1573be5259feb3c10cf14b42d`;
  exported collision `0.035981`; `audit_loss=0.081601`,
  `audit_swap_delta=4.872e-05`; coverage `0.983169`.
- SID gate `allow=true` with one diagnostic: effective rank `8.06` (limit 8.0).
- Stage3 launched at `20:52:00`.

## Stage3 and closure

- generation `Dec-02-2026_20-55-21`, 150/150 epochs, four ranks, beam 20;
  `R@5=0.07439851445180042`, `R@10=0.09308897141934443` (2,306 hits).
- paired: vs `base_rq` **+213 (+0.860 pp)**, vs `graphm3` **−162 (−0.654 pp)**,
  vs R2 163 `-244 (-0.985 pp)`, vs R2 123 `-260 (-1.050 pp)`; first failures
  `11932/8461/1288/785`; conditional `L2|L1=0.3410`, `L3|L2=0.7059`.
- Stage4 `PASS/archive_ready=true/issues=[]`; replay 13/13 PASS; R2 six-piece
  `r2:genrec/201/`.
- Outcome: H22/H26 REFUTED (coverage is not the binding constraint), H23/H24
  SUPPORTED, H25 INCONCLUSIVE; see `VERDICT.md`.
