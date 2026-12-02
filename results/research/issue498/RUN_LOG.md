# Issue #498 run log

## Mode

`FROZEN`: candidate mechanism, dedicated tests and issue evidence only.

## Target

`results/research/issue498/motif_ffl_coords.npz`
sha256 `35653c7341109bd0fd29c92e6aa0483aa3bc2d81631f216a6ea415b93bfa8126`;
digest `930bd7477e973a12…`; valid 7,432 / masked 2,490; 118,942 directed edges,
68,017 motif undirected edges, 265,123 FFLs.

## Next

Tests, four-rank smoke, frozen Stage2, layer record, SID gate, Stage3, Stage4,
analysis, R2.

## Tests and smoke

- Mechanism suite `7 passed` (`tests.log`): directed 3-cycle → zero, transitive
  triangle → unit edges, forest/V → zero, real target mask/hash, zero-weight,
  gradient, reload.
- Four-rank gloo smoke `DDP_OK world=4 loss=1.63077152 coord=0.00829349`
  (`ddp_smoke.log`).
- `PROVENANCE.json`: baseline `56eb2328`, changed `graphcoord.py` (declared
  identity) + `train_rqvae.py`; added `graphffl.py`, smoke, tests.

## Stage2 formal run

- run `stage2_031189f305a349ff888ba68774175880`, four ranks, 1024/rank, global
  4096, 1000 epochs, seed 42; occupancy `239/256/256` (max buckets `211/333/…`).
- SID sha256 `3bb023558903aaf0a74c67d2e465a1fef7a1585d83ee95e051d68f3fb820e133`;
  exported collision `0.070651`.
- SID gate `allow=true` (collision `0.0707`, quant `0.0611`, rank `4.41`; no warnings).
- Stage3 launched at `21:45:01`.

## Stage3 and closure

- generation `Dec-02-2026_21-47-21`, 150/150 epochs, four ranks, beam 20;
  `R@5=0.07347004682706282`, `R@10=0.09300823510414985` (2,304 hits).
- paired: vs `base_rq` **+211 (+0.852 pp)**, vs `graphm3` **−164 (−0.662 pp)**,
  vs R2 163 `-246 (-0.993 pp)`, vs R2 123 `-262 (-1.058 pp)`; first failures
  `11923/8455/1206/884`; conditional `L2|L1=0.3420`, `L3|L2=0.7255`.
- Stage4 `PASS/archive_ready=true/issues=[]`; replay 13/13 PASS; R2 six-piece
  `r2:genrec/205/`.
- Outcome: H31 REFUTED, H32 SUPPORTED; see `VERDICT.md`.
