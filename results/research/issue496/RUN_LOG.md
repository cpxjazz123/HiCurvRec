# Issue #496 run log

## Mode

`FROZEN`: candidate mechanism, dedicated tests and issue evidence only.

## Target

`results/research/issue496/motif_tri_sq_coords.npz`
sha256 `c7e5f122e7fbc75d0c07eef110491db03ca0f7cdcda53c79a958bd1a51cbf689`,
digest `a42651cdb67cfd49297c4611ab626e8b83c89d32326e6ff688935fe69e454aee`;
joint valid 9,761 / masked 161; triangle-zero 2,070, square-zero 167.

## Next

Tests, four-rank smoke, frozen Stage2, layer record, SID gate, Stage3, Stage4,
analysis, R2.

## Tests and smoke

- `38`-suite not applicable; the mechanism suite `8 passed` (`tests.log`):
  forest → zero, `K4` → `0.7 S_△`, `C4` → `0.3 S_□`, `C5` → zero, real target
  mask/hash, zero-weight, gradient, reload.
- Four-rank gloo smoke `DDP_OK world=4 loss=1.63077152 coord=0.00829349`
  (`ddp_smoke.log`).
- `PROVENANCE.json`: baseline `e2576a05`, changed `graphcoord.py` (declared
  identity) + `train_rqvae.py`; added `graphm34.py`, smoke, tests.

## Stage2 formal run

- run `stage2_9561295be543408c9e6070b63a612a34`, four ranks, 1024/rank, global
  4096, 1000 epochs, seed 42; occupancy `242/256/256` (max buckets `170/270/95`).
- SID sha256 `1fd84b63907a9991e4365d05f3230a779d2baa9677075716222d57c41aba475a`;
  exported collision `0.062084`.
- SID gate `allow=true` (collision `0.0621`, quant `0.0680`, rank `6.50`; no warnings).
- Stage3 launched at `21:19:36`.

## Stage3 and closure

- generation `Dec-02-2026_21-22-27`, 150/150 epochs, four ranks, beam 20;
  `R@5=0.07544808654932988`, `R@10=0.09389633457129017` (2,326 hits).
- paired: vs `base_rq` **+233 (+0.941 pp)**, vs `graphm3` **−142 (−0.573 pp)**,
  vs `graphm4` **+20 (+0.081 pp)**, vs R2 163 `-224 (-0.904 pp)`;
  first failures `11313/8846/1444/843`; conditional `L2|L1=0.3427`, `L3|L2=0.6870`.
- Stage4 `PASS/archive_ready=true/issues=[]`; replay 13/13 PASS; R2 six-piece
  `r2:genrec/203/`.
- Outcome: H27/H29 REFUTED, H28/H30 SUPPORTED; see `VERDICT.md`.
