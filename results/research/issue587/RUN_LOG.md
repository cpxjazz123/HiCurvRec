# Issue #587 run log

## Mode

`FROZEN`; only the `s_iso` scale and target wiring changed.

## Targets

| target | sha256 | s_iso | mean column var |
|---|---|---:|---:|
| `graphwedge_isospecricci_v2_coords.npz` | `4caeccd9…` | 0.0049659 | 1.0 |
| `graphm3_isospecricci_v2_coords.npz` | `2d69b066…` | 0.0113325 | 1.0 |

## Tests

- m3 **54 passed**; wedge **47 passed, 1 skipped**.
- Hard assertions: element mean square 1, mean column variance 1, row mean
  square RANK; all pass.
- DDP smoke both `DDP_OK world=4`.

## Stage2 — graphwedge

- Run `stage2_dd85285d615442d99508aadcfa775964`; collision
  `0.0442451119`; SID sha
  `8e6c42b8069a8c5fa8d9fa98c6eb50e3b0cd264a4bb9139c587cc07943ddf723`.

## Stage3 — graphwedge

- Run `Dec-04-2026_07-21-18`; **2,411 hits**, Recall@10
  `0.09732762796705959`; gate A **FAIL** (−70).
- Stage4 `PASS`; R2 `r2:genrec/282/`.
- Per issue order, gate B not run.

## Final state

Gate A FAIL; graphm3 v2 target built/tested but untrained.  No retry/seed/
ablation/reference retraining.
