# Issue #555 verdict — CurvAlignDiffRQ

## Verdict

**COMPLETED (negative, fault-free).** The same-manifold geodesic readout migrates the
#550 mechanism to the `graphwedge` target without code or archive faults, but it does not
pass phase-one gate A:

| run | hits | Recall@10 | Recall@5 |
|---|---:|---:|---:|
| **CurvAlignDiffRQ** | **2,378** | **0.0959954788** | **0.0765380268** |
| #501 `graphwedge` | 2,451 | 0.0989423543 | 0.0791215889 |

**−73 hits (−0.29469 pp)** vs `graphwedge`; gate A required **≥ 2,481** (+30). H16 is
refuted, H17 is supported, H18 is refuted. Stage4 is `PASS` / `archive_ready=true` /
`issues=[]`, and the six-piece run is archived at `r2:genrec/248/`. The result is a
mechanism outcome, not an implementation defect.

## Frozen protocol

| item | value |
|---|---|
| Stage2 | `stage2_fd0f966353a2434384aaa16d47c0c28a`, 4 ranks, 1024/rank, global 4096, 1000 epochs, seed 42 |
| SID | `06b21029cecf536f74afe06d37ba6077168249de73de2b905e06cdafd10b76cf` |
| Stage3 | `Dec-03-2026_18-49-33`, 4 ranks, 150 epochs, seed 42, beam 20 |
| test population | 24,772 rows; same population for every reference |
| Stage3 checkpoint | `3c3b3799cf6090e8ddd3c9ede8a92706ad19e1b65d055709e1b36c83c3fa2b97` |
| decode trace | `rank_mismatches=0`, rows 24,772; table 4.8 MB |

## Acceptance checklist

| item | status | evidence |
|---|---|---|
| C1 provenance / byte-identical core | PASS | `PROVENANCE.json`; `graphcoord.py`, `graphwedge.py`, `model/` unchanged from #501 |
| C2 geodesic readout + target sidecar | PASS | `curvdiff.py`; `target_identity.json`; candidate commit `52ecc777aa` |
| C3 tests, mutation, four-rank smoke | PASS | 56 tests pass; `DDP_OK ... HEAD_MOVED=True ENC_MOVED=True head_diff=0.000000000000` |
| C4 target coverage and geometry audit | PASS | coverage `0.9990929248135456`; `c*`/`s*` below |
| C5 Stage2 1000 epochs, four ranks | PASS | completion `exit_code=0`, 1005 metric rows, last epoch 1000 |
| C6 SID gate | PASS | `allow=true`, collision `0.02953034`; diagnostic warnings recorded below |
| C7 Stage3 150 epochs, same-run trace | PASS | `test_final.json`, `decode_trace.npz`, `decode_trace_table.csv`, 4 prediction shards |
| C8 Stage4 + R2 | PASS | audit `audit_20261203T080123Z.json`; `r2:genrec/248/`, 52 files |
| C9 report / phase-one gate | PASS (negative) | this verdict; gate A **not met** |

## Stage2 and SID gate

- Export: `differing_items=0` after checkpoint rewrite (`original_differing_items=72`,
  `same_l1=1.0`, `same_l3=1.0`, `tokens_match=true`); checkpoint
  `97286bde2eebe22621923b727883b7f8aea723b5d56ae0d35f1f186168dfe1da`.
- Collision `0.0295303366`; distinct L2 prefixes `7,277`; distinct L3 triples `9,629`;
  occupancy `[255,256,256]`; max buckets `[159,191,98]`; raw unique `9,628/9,922`;
  unique after extension `9,922`; refinement gain `0.576894` bits.
- Quantisation: `quant_error=0.1063748794` (above the 0.100 diagnostic band);
  `effective_rank=10.4784616934` (above the 8.0 limit). The hard admission condition is
  collision only, so `allow=true`; both warnings are retained here as diagnostics.
- Validation: `l1_hard_er=17.283157548`, `P=0.0919182948`, `N=0.0053183739`,
  `er=P/N=17.283157548`; `l1_positive_hit_rate=0.0919182948`.
- Readout audit: `audit_loss=0.0806784034`, `audit_swap_delta=3.5740435e-05`,
  `head_max_rank_diff=0.0`, target coverage `0.9990929248`.
- Target geometry: `c*=[-0.3187145,+0.6222178,+0.6609480,+0.6450862]`,
  `s*=[0.8212733,0.9956995,0.9963384,0.9960859]`. On the shared #550 geometry audit,
  adaptive raw distortion `0.0048351` vs isotropic `0.0486973` (10.1×) and `c=0`
  `0.0081275`; the target's own `audit_log_distortion=0.0048351`,
  `audit_relative_error_mean=0.0701661`, `audit_spearman=0.9558686`.

## Stage3 decomposition

Reference `graphwedge` values are the issue's fixed decomposition (`L1=12,807`,
`L2=7,965`, `L3=887`, 4th `=662`).

| quantity | CurvAlign | graphwedge | delta |
|---|---:|---:|---:|
| hits / R@10 | 2,378 / 0.0959955 | 2,451 / 0.0989424 | −73 / −0.29469 pp |
| L1 first failure | 12,335 | 12,807 | −472 (better) |
| L2 first failure | 8,939 | 7,965 | +974 (worse) |
| L3 first failure | 525 | 887 | −362 (better) |
| 4th-code / full-SID failure | 595 | 662 | −67 (better) |
| L2 given L1 | 0.2812575 | 0.3343084 | −5.3051 pp |
| L3 given L2 | 0.8499142 | 0.7782500 | +7.1664 pp |
| full SID given L3 | 0.7998655 | 0.7873434 | +1.2522 pp |
| zero-hit L1 / L2 / L3 / full | 0.49794 / 0.85879 / 0.87999 / 0.90400 | 0.51699 / 0.83853 / 0.87433 / 0.90106 | — |
| `er` | 17.28316 | 16.38226 | +0.90090 |

The geodesic readout did what it was designed to do at L1 (472 fewer first failures) and
L3 (362 fewer), but the gain was more than consumed by L2 first failures (+974): the
readout metric changes the encoder/head geometry, not the hard L2 assignment, and the
resulting code partition is worse for the prefix that dominates the remaining errors.

## Paired comparisons (same 24,772 rows)

`candidate_only / reference_only` are row-level swaps; `net` is hits difference.

| reference | hits | net | pp | candidate only | reference only |
|---|---:|---:|---:|---:|---:|
| #501 `graphwedge` | 2,451 | **−73** | −0.29469 | 408 | 481 |
| #550 `graphwedge_curvdiff` | 2,453 | −75 | −0.30276 | 424 | 499 |
| #488 `graphm3` | 2,468 | −90 | −0.36331 | 489 | 579 |
| `graphm4` | 2,306 | +72 | +0.29065 | 516 | 444 |
| `base_rq` | 2,093 | +285 | +1.15049 | 896 | 611 |
| `graphm3_curvdiff` | 2,259 | +119 | +0.48038 | 546 | 427 |
| `graphm3_curvdiff2` | 2,289 | +89 | +0.35928 | 518 | 429 |
| `graphm3_gyrocompose` | 2,312 | +66 | +0.26643 | 535 | 469 |
| `graphm4_curvdiff` | 2,313 | +65 | +0.26239 | 498 | 433 |
| R2 163 `graphcoord` | 2,550 | −172 | −0.69433 | 428 | 600 |
| R2 123 `beh_rq` | 2,566 | −188 | −0.75892 | 627 | 815 |

## Interpretation

- **H16 refuted.** Removing the tangent-frame readout did not recover the `graphwedge`
  level; the L1 improvement exists but is not the binding constraint.
- **H17 supported.** The readout-only change leaves the hard SID assignment at or below
  `graphwedge`; the run is `−73`.
- **H18 refuted.** The frozen `c*`/`s*` metric was stable but did not beat `graphwedge`.
- The next mechanism should target the L2 hard-code assignment / prefix partition, not
  another readout metric. The measured `quant_error=0.1064` and `effective_rank=10.48`
  warnings are consistent with a partition that is not organised enough for L2.
- No ablation, seed replication, or post-hoc tuning was performed. The single formal run
  is the decision.

## Archive

- Stage4: `results/research/stage4/audits/audit_20261203T080123Z.json` (copied to
  `results/research/issue555/stage4_audit.json`): `verdict=PASS`,
  `archive_ready=true`, `issues=[]`.
- R2: `r2:genrec/248/`, 52 files, six-piece layout; ledger key `248` in
  `results/research/issue139/r2_ledger.json`; note `issue555-curv-align-stage3-r2378`.
- Stage3 generation: `results/stage3_T5Train/TIGER_2018_graphwedge_curvalign_rq/logs/Amazon_2018_Instruments/Dec-03-2026_18-49-33`.
