# Issue #586 run log

## Mode

`FROZEN`; only standardization, target wiring and tests changed.

## Targets

| target | sha256 | s_iso | column var range |
|---|---|---:|---|
| `graphwedge_isospecricci_coords.npz` | `40ccf98a…` | 0.0280913 | `0.01745–0.11268` |
| `graphm3_isospecricci_coords.npz` | `f7c70398…` | 0.0641063 | `0.02068–0.04912` |

## Tests

- m3 **54 passed**; wedge **47 passed, 1 skipped**.
- Isotropic `sd` equality, unit RMS and distance-ratio tests pass.
- DDP smoke both `DDP_OK world=4`.

## Stage2 — graphwedge

- Run `stage2_62c99410b95743ec811403292d505f2b`; collision
  `0.0854666398`; SID sha
  `c2d6a81a0ebff189cc9127c97429527ddd3bec24fed37a35fe733bc348cb270d`.
- Quant error 0.055518, effective rank 9.9085.

## Stage3 — graphwedge

- Run `Dec-04-2026_06-56-51`; **2,340 hits**, Recall@10 `0.0944614888`.
- Gate A **FAIL** (−141 vs 2,481; −270 vs #579, −259 vs #584).
- Stage4 `PASS`; R2 `r2:genrec/280/`.
- Per issue order, gate B was not run.

## Final state

Gate A FAIL; graphm3 iso target built/tested but untrained.  No retry/seed/
ablation/reference retraining.
