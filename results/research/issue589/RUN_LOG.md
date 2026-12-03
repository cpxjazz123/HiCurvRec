# Issue #589 run log

## Mode

`FROZEN`; dual target/readout/trainer and dedicated tests.

## Targets

| target | sha256 | local digest | w_local |
|---|---|---:|---:|
| `graphwedge_dualgeospec_coords.npz` | `fa1e92eb…` | `76a10767…` | 0.1652 |
| `graphm3_dualgeospec_coords.npz` | `26af9928…` | `4ba4642e…` | 0.1479 |

## Tests

- m3 **52 passed** before the dual test; wedge **45 passed, 1 skipped**.
- Added `test_dual_head.py`: the actual STE behaviour is that local loss trains
  `head_local` only; codebook/encoder gradients are zero.
- DDP smoke both `DDP_OK world=4`.

## Stage2 — graphwedge

- Run `stage2_d67c27632de54c1f9f925f8160f23cf9`; collision
  `0.0397097359`; SID sha
  `4a974b848753a85fae4421a05400677fb874e72fc949b28112597340468802ec`.

## Stage3 — graphwedge

- Run `Dec-04-2026_07-48-06`; **2,512 hits**, Recall@10
  `0.10140481188438559`; gate A **PASS** (+31).
- Stage4 `PASS`; R2 `r2:genrec/283/`.

## Stage2 — graphm3

- Run `stage2_327e82fc0f2f4c059aa7fd2b573b13f1`; collision
  `0.0792178996`; SID sha
  `0153acd8e87d9c733f40e85e24f5e081a86f6534696ba8a0232d49b4f6c40dbe`.

## Stage3 — graphm3

- Run `Dec-04-2026_08-03-59`; **2,396 hits**, Recall@10 `0.0967221056`;
  gate B **FAIL** (−72).
- Stage4 `PASS`; R2 `r2:genrec/284/`.

## Final state

Gate A PASS 2,512; gate B FAIL 2,396.  No retry/seed/ablation/reference retraining.
