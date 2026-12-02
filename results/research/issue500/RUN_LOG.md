# Issue #500 run log

## Mode

`FROZEN`: candidate mechanism, dedicated tests and issue evidence only.

## Target

`results/research/issue500/motif_recip_coords.npz`
sha256 `ece35a2f67dab9b56005da86dcfcca55fd4bc8b567237f4b47d3092b1ca288f5`;
118,942 directed edges → 3,578 reciprocal undirected edges (6.02%);
valid 2,052 / masked 7,870 (20.7% coverage).

## Next

Tests, four-rank smoke, frozen Stage2, layer record, SID gate, Stage3, Stage4,
analysis, R2.

## Tests and smoke

- Mechanism suite `6 passed` (`tests_r2.log`): single path/directed 3-cycle → 0,
  bidirectional pair survives, real target mask/hash, zero-weight, gradient, reload.
- Four-rank gloo smoke `DDP_OK world=4 loss=1.63077152 coord=0.00829349`
  (`ddp_smoke.log`).
- `PROVENANCE.json`: baseline `a5d667ce`, changed `graphcoord.py` (declared
  identity) + `train_rqvae.py`; added `graphrecip.py`, smoke, tests.

## Stage2 formal run

- run `stage2_1bb7ebbd6ffb4b2fb1b55251fbffff0a`, four ranks, 1024/rank, global
  4096, 1000 epochs, seed 42; occupancy `250/255/256` (max buckets `128/280/…`).
- SID sha256 `01ec58a1f77eb7f205ee1994add79abf6ccf0fa1dd98c1ae90c124e94469a6cb`;
  exported collision `0.044245`.
- SID gate `allow=true` (collision `0.0442`, quant `0.0702`, rank `5.63`; no warnings).

## Stage3 and closure

- generation `Dec-02-2026_22-11-59`, 150/150 epochs, four ranks, beam 20;
  `R@5=0.06882770870337478`, `R@10=0.08606491199741644` (2,132 hits).
- paired: vs `base_rq` **+39 (+0.157 pp)**, vs `graphm3` **−336 (−1.356 pp)**,
  vs `graphffl` −172 (−0.694 pp), vs R2 163 −418 (−1.687 pp), vs R2 123
  −434 (−1.752 pp); first failures `13612/7040/1197/791`; conditional
  `L2|L1=0.3692`, `L3|L2=0.7095`; `l1_hard_er=19.157`.
- Stage4 `PASS/archive_ready=true/issues=[]`; replay 13/13 PASS; R2 six-piece
  `r2:genrec/206/` (46 files).
- Outcome: H33 REFUTED, H34/H35 SUPPORTED; see `VERDICT.md`.
