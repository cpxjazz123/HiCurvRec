# Issue #582 run log

## Mode

`FROZEN`; only the mechanism, target wiring and dedicated tests changed.

## Targets

| target | sha256 | alpha_+ | K_sph | diagonal max |
|---|---|---:|---|---:|
| `graphwedge_cauchyricci_coords.npz` | `24f3211f…` | 1.113617 | `[1.2437, 3.0286]` | 0.0 |
| `graphm3_cauchyricci_coords.npz` | `32dcd23d…` | 1.025543 | `[1.0621, 2.7211]` | 0.0 |

## Tests

- m3: **52 passed**; wedge: **45 passed, 1 skipped**.
- DDP smoke: both `DDP_OK world=4 loss=1.63077152 coord=0.00829349`.

## Stage2 — graphwedge

- Run `stage2_3625fcede21a4004bac0caf9e8b6c562`; collision
  `0.03809715783108247`; SID sha
  `cbbe3702d7f25bd30335f9908e6babdf6b1cab9ac31ebe1c71bf856b0a94da23`.

## Stage3 — graphwedge

- Run `Dec-04-2026_05-50-26`; **2,472 hits**, Recall@10 `0.09979008558049411`,
  Recall@5 `0.08158404650411755`.
- Gate A **FAIL** (2,472 < 2,481; +21 vs #501 but −138 vs #579, −96 vs #580).
- Stage4 `PASS`; R2 `r2:genrec/276/`.
- Per issue order, gate B was not run.

## Final state

Gate A FAIL; no gate-B training.  No retry/seed/ablation/reference retraining.
