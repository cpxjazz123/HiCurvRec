# Issue #558 verdict — IsoGeoAlignRQ

## Verdict

**COMPLETED (negative, fault-free).** Block-RMS locking removed the #555 rank explosion
(`effective_rank 10.4785 -> 3.0740`) and pulled `quant_error` into the admission band
(`0.106375 -> 0.094556`), but it did not recover L2 or the baseline:

| run | hits | Recall@10 | Recall@5 |
|---|---:|---:|---:|
| **IsoGeoAlignRQ** | **2,317** | **0.0935330212** | **0.0748021960** |
| #501 `graphwedge` | 2,451 | 0.0989423543 | 0.0791215889 |
| #555 `CurvAlignDiffRQ` | 2,378 | 0.0959954788 | 0.0765380268 |

**−134 hits (−0.54093 pp) vs `graphwedge`**; gate A required **≥ 2,481** hits, so the
phase-one gate is not met. Stage4 is `PASS` / `archive_ready=true` / `issues=[]`, and the
six-piece run is archived at `r2:genrec/249/`. H20 is refuted, H21 is supported, H19 is
inconclusive: the radial lock explains the rank symptom but not the L2 partition loss.

## Frozen protocol

| item | value |
|---|---|
| Stage2 | `stage2_5199592fe6694d4c87067f6f295aed34`, 4 ranks, 1024/rank, global 4096, 1000 epochs, seed 42 |
| SID | `d720102b139a47155c8223cb9329972a9eed33c3b60a019bbc1a03d1401b1fae` |
| Stage3 | `Dec-03-2026_19-31-57`, 4 ranks, 150 epochs, seed 42, beam 20 |
| test population | 24,772 rows |
| Stage3 checkpoint | `9cf1211b5996ac497e03e6125ea380ebce2f38b8590d2da79eed35eeaf4622ed` |
| decode trace | `rank_mismatches=0`, rows 24,772; table 4.8 MB |
| Stage2 checkpoint | `b34097c859001f198a87cd1ff7280d60f3be48a37725058e910dfa6879d6a5dd` |

## Acceptance checklist

| item | status | evidence |
|---|---|---|
| C1 provenance / byte-identical core | PASS | `PROVENANCE.json`; `graphcoord.py`, `graphwedge.py`, `model/` unchanged from #501; changed `train_rqvae.py` + added `curvdiff.py` |
| C2 radial-locked geometry + target sidecar | PASS | `curvdiff.iso_geodesic_coordinate_loss`; `target_identity.json`; target sha `287502766f...b648d57` |
| C3 tests / mutation / four-rank smoke | PASS | 57 tests pass; `DDP_OK ... HEAD_MOVED=True ENC_MOVED=True head_diff=0.000000000000` |
| C4 target identity and geometry audit | PASS | coverage `0.9990929248`; `c*/s*` below; held-out raw/isotropic audit recorded |
| C5 Stage2 1000 epochs, four ranks | PASS | completion `exit_code=0`, epoch 1000, 4-rank metrics |
| C6 SID gate | PASS | `allow=true`; collision `0.04364040 < 0.40`; no warnings |
| C7 Stage3 150 epochs, same-run trace | PASS | `test_final.json`, `decode_trace.npz`, `decode_trace_table.csv`, 4 prediction shards |
| C8 Stage4 + R2 | PASS | audit `audit_20261203T084158Z.json`; `r2:genrec/249/`, 52 files |
| C9 report / phase-one gate | PASS (negative) | this verdict; gate A **not met** |

## Stage2 diagnostics

- Export: `differing_items=0` after checkpoint rewrite (`original_differing_items=44`,
  `same_l1=1.0`, `same_l3=1.0`, `tokens_match=true`).
- Collision `0.0436403951`; occupancy `[252,251,256]`; max buckets `[152,207,89]`;
  distinct L2/L3 `6,835/9,489`; raw unique `9,489/9,922`; refinement gain `0.700015` bits.
- `quant_error=0.0945563383` (inside the 0.035–0.100 diagnostic band);
  `effective_rank=3.0740248578` (below 8.0). This is the intended radial-lock response,
  though not the issue's optimistic ~0.060 target.
- `l1_hard_er=15.4790762845`, `P=0.0905457775`, `N=0.0058495595`,
  `er=P/N=15.4790762845`; `audit_loss=0.0947313234`,
  `audit_swap_delta=3.6858022e-05`, `head_max_rank_diff=0.0`.
- Target: `c*=[-0.3187145,+0.6222178,+0.6609480,+0.6450862]`,
  `s*=[0.8212733,0.9956995,0.9963384,0.9960859]`; coverage `0.9990929248`;
  raw adaptive distortion `0.0048351` vs zero-curvature `0.0081275`; isotropic
  `0.0486973`.

## Stage3 decomposition

Reference `graphwedge` values are the issue's fixed decomposition
(`L1=12,807`, `L2=7,965`, `L3=887`, 4th `=662`).

| quantity | IsoGeoAlign | graphwedge | #555 | delta vs graphwedge |
|---|---:|---:|---:|---:|
| hits / R@10 | 2,317 / 0.0935330 | 2,451 / 0.0989424 | 2,378 / 0.0959955 | −134 / −0.54093 pp |
| L1 first failure | 12,044 | 12,807 | 12,335 | −763 (better) |
| L2 first failure | 9,140 | 7,965 | 8,939 | **+1,175 (worse)** |
| L3 first failure | 598 | 887 | 525 | −289 (better) |
| 4th-code / full-SID failure | 673 | 662 | 595 | +11 (slightly worse) |
| L2 given L1 | 0.2818982 | 0.3343084 | 0.2812575 | −5.2410 pp |
| L3 given L2 | 0.8333333 | 0.7782500 | 0.8499142 | +5.5083 pp |
| full SID given L3 | 0.7749164 | 0.7873434 | 0.7998655 | −1.2427 pp |
| zero-hit L1/L2/L3/full | 0.48619 / 0.85516 / 0.87930 / 0.90647 | 0.51699 / 0.83853 / 0.87433 / 0.90106 | 0.49794 / 0.85879 / 0.87999 / 0.90400 | — |
| `er` | 15.47908 | 16.38226 | 17.28316 | −0.90318 |

The lock pushed L1 to its best value among the compared runs and kept L3 better than
graphwedge, but L2 absorbed the gain: 9,140 first failures, 1,175 worse than graphwedge.
The readout is no longer radially inflated, so the remaining failure is on the hard-code
L2 partition rather than the geodesic readout scale.

## Paired comparisons (same 24,772 rows)

| reference | hits | net | pp | candidate only | reference only |
|---|---:|---:|---:|---:|---:|
| #501 `graphwedge` | 2,451 | **−134** | −0.54093 | 421 | 555 |
| #555 `CurvAlignDiffRQ` | 2,378 | −61 | −0.24625 | 411 | 472 |
| #488 `graphm3` | 2,468 | −151 | −0.60956 | 419 | 570 |
| `graphm4` | 2,306 | +11 | +0.04440 | 485 | 474 |
| `base_rq` | 2,093 | +224 | +0.90425 | 849 | 625 |
| `graphm3_curvdiff` | 2,259 | +58 | +0.23414 | 489 | 431 |
| `graphm3_curvdiff2` | 2,289 | +28 | +0.11303 | 455 | 427 |
| `graphm3_gyrocompose` | 2,312 | +5 | +0.02018 | 485 | 480 |
| `graphm4_curvdiff` | 2,313 | +4 | +0.01615 | 478 | 474 |
| `graphwedge_curvdiff` | 2,453 | −136 | −0.54901 | 381 | 517 |
| R2 163 `graphcoord` | 2,550 | −233 | −0.94058 | 365 | 598 |
| R2 123 `beh_rq` | 2,566 | −249 | −1.00517 | 611 | 860 |

## Interpretation

- **H20 refuted.** The radial lock did not preserve the #555 L3/4th gains or recover L2;
  total hits fell from 2,378 to 2,317 and gate A remains 164 hits away.
- **H21 supported.** `effective_rank` and `quant_error` are no longer the failing
  diagnostics, yet L2 first failures are 9,140. The next mechanism should target the L2
  hard-code assignment/prefix partition, not another radial readout constraint.
- **H19 inconclusive.** The lock fixed the rank symptom and improved quantisation, but the
  observed L2 regression persists, so the radial channel alone is not the full causal
  explanation.
- No seeds, ablations, retraining of the baseline, or post-hoc tuning were performed.

## Archive

- Stage4: `results/research/stage4/audits/audit_20261203T084158Z.json` (copied to
  `results/research/issue558/stage4_audit.json`): `verdict=PASS`,
  `archive_ready=true`, `issues=[]`.
- R2: `r2:genrec/249/`, 52 files, six-piece layout; ledger key `249` in
  `results/research/issue139/r2_ledger.json`; note `issue558-isogeoalign-stage3-r2317`.
- Stage3 generation:
  `results/stage3_T5Train/TIGER_2018_graphwedge_isogeoalign_rq/logs/Amazon_2018_Instruments/Dec-03-2026_19-31-57`.
