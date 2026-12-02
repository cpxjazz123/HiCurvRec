# Issue #527 closed — IsoCurvRQ locks the energy and fixes the L3 collision, but loses L1

## Final run (single frozen protocol, 24,772 rows)
| reference | hits | Δ hits | Δ pp |
|---|---:|---:|---:|
| **`graphm3_isocurv`** | **2,224** | — | — |
| `graphm3` | 2,468 | **−244** | −0.985 |
| #525 `graphm3_curvchart2` | 2,281 | −57 | −0.230 |
| `base_rq` | 2,093 | +131 | +0.529 |
| R2 163 / R2 123 | 2,550 / 2,566 | −326 / −342 | −1.316 / −1.381 |

`test_R@10 = 0.08977878249636687`; `test_R@5 = 0.07375262393024383`.

## Layer decomposition
| stage | graphm3 | #525 | IsoCurvRQ |
|---|---:|---:|---:|
| L1 survivors | 12,501 | 12,555 | **11,669** |
| L2 survivors | 4,397 | 4,728 | 4,365 |
| L3 survivors | 3,236 | 3,408 | 3,022 |
| final hits | 2,468 | 2,281 | 2,224 |
| L2\|L1 | 0.3517 | 0.3766 | 0.3741 |
| L3\|L2 | 0.7360 | 0.7208 | 0.6923 |
| 4th-level collision loss | 768 | 1,127 | **798** |

First failures 13,103 / 7,304 / 1,343 / 798; `er = 12.077`.

## What was fixed and what broke
- **Energy drift is gone**: endpoint `actual_energy_ratio_h = 1.01045`,
  `actual_energy_ratio_y = 1.00085` (vs #525 `2.4221 / 1.0869`); radius_h broadcast
  every 25 epochs, frozen over 976–1000; `chart/head_max_rank_diff = 0.0`.
- **L3 pullback works**: the 4th-level collision loss falls from 1,127 to 798, next to
  the Euclidean 768; collision 0.084862, occupancy 237/255/256.
- **L1 lost more than that**: 11,669 survivors (−832 vs graphm3, −886 vs #525). The
  25-epoch recalibration keeps the energy ratio at 1 but makes the L1/L2 codebooks
  track a moving chart; this is the recorded next hypothesis (H4, untested because the
  single-run rule forbids an isolated arm).

## Verification and decision
- 65 unit tests + 4-rank smoke pass; Stage2 exit 0 at 1,000 epochs; SID
  `b4a5aaaa...`; Stage3 gate `allow=true` (collision 0.0955);
  Stage4 `verdict=PASS, archive_ready=true, issues=[]`.
- Because the verified run is ≤ 2,468, the seventh-generation IsoCurvRQ line closes.
  Next: attack L1 code capacity / assignment stability under a changing latent scale.
