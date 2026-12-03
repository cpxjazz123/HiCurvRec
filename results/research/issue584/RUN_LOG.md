# Issue #584 run log

## Mode

`FROZEN`; mechanism and dedicated tests only.

## Targets

| target | sha256 | kappa | top-5 |
|---|---|---:|---|
| `graphwedge_myersheat_coords.npz` | `c41e1cd7…` | 0.0 | identical to #579 |
| `graphm3_myersheat_coords.npz` | `2af18cb7…` | 0.381336 | `1.770883, 1.452636, 1.452583, …` |

## Tests

- m3 **55 passed**; wedge **48 passed, 1 skipped**.
- Heat dense equivalence, symmetry, zero diagonal and zero-kappa delegation pass.
- DDP smoke both `DDP_OK world=4`.

## Stage2 — graphwedge

- Run `stage2_4291aa206186460b95f2cf2ba97a5000`; collision
  `0.0351743600`; SID sha
  `ba2922e162e9a6b65f6459a6c052ac5dc330965ece67bc11c23e8a964c03800e`.

## Stage3 — graphwedge

- Run `Dec-04-2026_06-17-29`; **2,599 hits**, Recall@10
  `0.10491684159534959`; gate A **PASS** (+118; −11 vs #579).
- Stage4 `PASS`; R2 `r2:genrec/277/`; analysis `stage3_analysis.json`.

## Stage2 — graphm3

- Run `stage2_21b254ced48f4af2b37d9d7759b70cdf`; collision
  `0.0812336223`; SID sha
  `dd68817f5aa9f7a672b8436d872d0d27c4dc19a86aaf33362b2e6bfd79c1d480`.

## Stage3 — graphm3

- Run `Dec-04-2026_06-32-46`; **2,346 hits**, Recall@10
  `0.0947036977232359`; gate B **FAIL** (−122; −20 vs #579, −16 vs #580).
- Stage4 `PASS`; R2 `r2:genrec/279/`; analysis `stage3_analysis_m3.json`.

## Final state

Gate A PASS 2,599; gate B FAIL 2,346.  No retry/seed/ablation/reference retraining.
