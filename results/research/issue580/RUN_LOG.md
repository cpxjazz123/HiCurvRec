# Issue #580 run log

## Mode

`FROZEN`; mechanism and dedicated tests only.

## Diagnosis

`#579` defect confirmed; wedge `g_rank=0.454021 > g_dist=0.405094 -> eta=1`;
graphm3 `g_rank=0 -> eta=0`.  See `DIAGNOSIS.md`.

## Targets

| target | sha256 | eta | top-5 |
|---|---|---:|---|
| `graphwedge_zdrankricci_coords.npz` | `848f04c4…` | 1.0 | `1.471474, 0.788347, …` |
| `graphm3_zdrankricci_coords.npz` | `4efe7b83…` | 0.0 | `1.482250, 1.256015, 1.25, 1.25, 1.25` |

## Tests

- m3: **55 passed**; wedge: **48 passed, 1 skipped**.
- DDP smoke: both `DDP_OK world=4 loss=1.63077152 coord=0.00829349`.

## Stage2 — graphwedge

- Run `stage2_a89da2f9dbf54ec5b7262c1d4d18ba49`; collision
  `0.034972787744406375`; SID sha
  `43e9bfa6635e6f26fd615e90be7612e994b629bd0d97ba74b357abd5db77086c`.

## Stage3 — graphwedge

- Started `2026-12-04T05:28:31` (UTC+11), pid `2459848`, four-rank T5, 150
  epochs, seed 42, beam 20.

## Stage3 — graphwedge result

- Run `Dec-04-2026_05-12-12`; **2,568 hits**, Recall@10
  `0.10366542870983368`, Recall@5 `0.08380429517196836`.
- Gate A **PASS** (+87; −42 vs #579, −5 vs #572, +37 vs #576, +18 vs R2 163).
- Stage4 `PASS`; R2 `r2:genrec/273/`; analysis `stage3_analysis.json`.

## Stage2 — graphm3

- Run `stage2_53202bff1d704256ac77416d59551b8d`; actual exported SID sha
  `188f0ac7dafc5b3fb8542b47bf180e8d5440fbfd9b25ed71f47f5f375e37367a`
  (the early measurement caught the pre-export SID and was re-recorded).
- collision `0.07720217698044751`; quant_error `0.0594499300`; effective_rank
  `3.9486351465`; `eta=0`, `c_eff=0`.

## Stage3 — graphm3 result

- Run `Dec-04-2026_05-26-28`; **2,362 hits**, Recall@10
  `0.0953495882447925`, Recall@5 `0.07782980784756983`.
- Gate B **FAIL** (−106; +75 vs #572, −5 vs #576, −4 vs #579).
- Stage4 `PASS`; R2 `r2:genrec/274/`; analysis `stage3_analysis_m3.json`.

## Final state

- Gate A PASS 2,568; gate B FAIL 2,362.
- Both Stage4 PASS; no retry/seed/ablation/reference retraining.
