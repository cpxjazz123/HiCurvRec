# Issue #560 verdict — HierCurvPrefixRQ

## Verdict

**COMPLETED (negative, fault-free).** Explicit `s1/s2/s3` prefix supervision changed the
L2 path (L2 first failures 9,140 → 9,031) but did not recover L2 or the baseline:

| run | hits | Recall@10 | Recall@5 |
|---|---:|---:|---:|
| **HierCurvPrefixRQ** | **2,242** | **0.0905054093** | **0.0726626837** |
| #501 `graphwedge` | 2,451 | 0.0989423543 | 0.0791215889 |
| #558 `IsoGeoAlignRQ` | 2,317 | 0.0935330212 | 0.0748021960 |
| #555 `CurvAlignDiffRQ` | 2,378 | 0.0959954788 | 0.0765380268 |

**−209 hits (−0.84369 pp) vs `graphwedge`**; gate A required **≥ 2,481** hits, so the
phase-one gate is not met. Stage4 is `PASS` / `archive_ready=true` / `issues=[]`, and the
six-piece run is archived at `r2:genrec/251/`. H23 is refuted; H24 is supported; H22 is
inconclusive.

## Frozen protocol

| item | value |
|---|---|
| Stage2 | `stage2_8efd88fc7ed84d4ab29c7802cafa7624`, 4 ranks, 1024/rank, global 4096, 1000 epochs, seed 42 |
| SID | `2652a66bd2282e94f2628d90fa6a1fea84c9b8fd10f2b3c44a9778c79f73a325` |
| Stage3 | `Dec-03-2026_20-13-09`, 4 ranks, 150 epochs, seed 42, beam 20 |
| test population | 24,772 rows |
| Stage3 checkpoint | `4f4e8a334ca8b07a833fe9e74f557a034da34752020a88e36fb0e3ad09c380ac` |
| decode trace | `rank_mismatches=0`, rows 24,772 |

## Acceptance checklist

| item | status | evidence |
|---|---|---|
| C1 provenance / core identity | PASS | `PROVENANCE.json`; `graphcoord.py`, `graphwedge.py` identical to #501; model exposes prefixes |
| C2 prefix API + hierarchical loss + sidecar | PASS | `RQLayer(return_prefixes=True)`, `iso_geodesic_prefix_loss`, `target_identity.json` |
| C3 tests/mutation/four-rank smoke | PASS | 62 tests; `DDP_OK ... HEAD_MOVED=True ENC_MOVED=True head_diff=0.000000000000` |
| C4 target identity/coverage | PASS | coverage `0.9990929248`; target `c*/s*` unchanged |
| C5 Stage2 1000 epochs, four ranks | PASS | completion `exit_code=0`; prefix audit losses recorded |
| C6 SID gate | PASS | `allow=true`; collision `0.02882483`; quant warning `0.1216` |
| C7 Stage3 150 epochs, same-run trace | PASS | `test_final.json`, `decode_trace.npz`, table, 4 prediction shards |
| C8 Stage4 + R2 | PASS | audit `audit_20261203T092218Z.json`; `r2:genrec/251/`, 53 files |
| C9 report / gate A | PASS (negative) | this verdict; gate A **not met** |

## Stage2 diagnostics

- Export: `differing_items=0`; collision `0.02892562`; occupancy `[255,255,256]`;
  max buckets `[156,152,77]`; raw unique `9,635/9,922`; distinct L2/L3 `7,449/9,636`;
  refinement gain `0.541784` bits.
- `quant_error=0.1216214008` (above the 0.100 diagnostic band),
  `effective_rank=3.5147990`; `l1_hard_er=14.4672364`, P `0.07787018`,
  N `0.00538252`, `er=14.4672364`.
- `audit_loss=0.0943339691`, `audit_swap_delta=3.3631921e-05`,
  `head_max_rank_diff=0.0`.
- Prefix audit losses `s1/s2/s3 = 0.10297623 / 0.09444464 / 0.09166382`;
  prefix swap deltas `3.46676e-05 / 3.34084e-05 / 3.34755e-05`. The three prefixes are
  active; the final prefix is exactly the public quantized vector.
- Target: `c*=[-0.3187145,+0.6222178,+0.6609480,+0.6450862]`,
  `s*=[0.8212733,0.9956995,0.9963384,0.9960859]`; coverage `0.9990929248`.

## Stage3 decomposition

Reference `graphwedge` values are the issue's fixed decomposition
(`L1=12,807`, `L2=7,965`, `L3=887`, 4th `=662`).

| quantity | HierCurvPrefix | graphwedge | #558 | #555 | delta vs graphwedge |
|---|---:|---:|---:|---:|---:|
| hits / R@10 | 2,242 / 0.0905054 | 2,451 / 0.0989424 | 2,317 / 0.0935330 | 2,378 / 0.0960 | **−209 / −0.84369 pp** |
| L1 first failure | 12,285 | 12,807 | 12,044 | 12,335 | −522 (better) |
| L2 first failure | 9,031 | 7,965 | 9,140 | 8,939 | **+1,066 (worse)** |
| L3 first failure | 512 | 887 | 598 | 525 | −375 (better) |
| 4th-code / full-SID failure | 702 | 662 | 673 | 595 | +40 (worse) |
| L2 given L1 | 0.2767678 | 0.3343084 | 0.2818982 | 0.2812575 | −5.7541 pp |
| L3 given L2 | 0.8518519 | 0.7782500 | 0.8333333 | 0.8499142 | +7.3602 pp |
| full SID given L3 | 0.7615489 | 0.7873434 | 0.7749164 | 0.7998655 | −2.5795 pp |
| zero-hit L1/L2/L3/full | 0.49592 / 0.86049 / 0.88116 / 0.90949 | 0.51699 / 0.83853 / 0.87433 / 0.90106 | 0.48619 / 0.85516 / 0.87930 / 0.90647 | 0.49794 / 0.85879 / 0.87999 / 0.90400 | — |
| `er` | 14.46724 | 16.38226 | 15.47908 | 17.28316 | −1.91502 |

Prefix supervision shifted the failure profile: L1 and L3 improved versus graphwedge, but
L2 remained 1,066 above the baseline and total hits fell below #558. The middle-prefix
gradient is active (prefix audit losses and swaps are nonzero), but supervising it alone
does not fix the hard-code partition; the next lever is the L2 assignment/codebook.

## Paired comparisons (same 24,772 rows)

| reference | hits | net | pp | candidate only | reference only |
|---|---:|---:|---:|---:|---:|
| #501 `graphwedge` | 2,451 | **−209** | −0.84369 | 358 | 567 |
| #558 `IsoGeoAlignRQ` | 2,317 | −75 | −0.30276 | 372 | 447 |
| #555 `CurvAlignDiffRQ` | 2,378 | −136 | −0.54901 | 373 | 509 |
| #488 `graphm3` | 2,468 | −226 | −0.91232 | 379 | 605 |
| `graphm4` | 2,306 | −64 | −0.25836 | 423 | 487 |
| `base_rq` | 2,093 | +149 | +0.60149 | 808 | 659 |
| `graphm3_curvdiff` | 2,259 | −17 | −0.06863 | 433 | 450 |
| `graphm3_curvdiff2` | 2,289 | −47 | −0.18973 | 417 | 464 |
| `graphm3_gyrocompose` | 2,312 | −70 | −0.28258 | 446 | 516 |
| `graphm4_curvdiff` | 2,313 | −71 | −0.28661 | 431 | 502 |
| `graphwedge_curvdiff` | 2,453 | −211 | −0.85177 | 347 | 558 |
| R2 163 `graphcoord` | 2,550 | −308 | −1.24334 | 358 | 666 |
| R2 123 `beh_rq` | 2,566 | −324 | −1.30793 | 578 | 902 |

## Interpretation

- **H23 refuted.** Convex prefix weights did not preserve the #558 L1 level and did not
  recover L2; total hits fell to 2,242.
- **H24 supported.** L2 first failures remain 9,031 (> 7,965) with non-degenerate prefix
  gradients and healthy effective rank. The bottleneck is the L2 codebook/assignment, not
  missing prefix supervision.
- **H22 inconclusive.** Prefix supervision changed L2 by only −109 first failures and
  degraded L1; the evidence does not establish the prefix vacuum as the sole cause.
- No seeds, ablations, baseline retraining, or post-hoc tuning were performed.

## Archive

- Stage4: `results/research/stage4/audits/audit_20261203T092218Z.json` (copied to
  `results/research/issue560/stage4_audit.json`): `verdict=PASS`,
  `archive_ready=true`, `issues=[]`.
- R2: `r2:genrec/251/`, 53 files, six-piece layout; ledger key `251`; note
  `issue560-hiercurv-stage3-r2242`.
- Stage3 generation:
  `results/stage3_T5Train/TIGER_2018_graphwedge_hiercurv_rq/logs/Amazon_2018_Instruments/Dec-03-2026_20-13-09`.
