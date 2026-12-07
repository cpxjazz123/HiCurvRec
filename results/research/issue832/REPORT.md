# Issue #832 REPORT — graphwedge K_geo v21

## 1. Stage2 (4-card DDP)

| field | value |
|---|---|
| run_id | `stage2_aae8c32cff0a42d181fca7d08f3d82cd` |
| protocol | world 4, per-rank 1024, accum 1, global 4096, 1000/1000 epochs, seed 42 |
| exit / receipt | 0, `completion_receipt.json` |
| SID | `item_sids.json` sha `b512cb79cef4a7184112e84b187630eed477ec40f668b1173a6cf4dd06da2097` |
| export check | rewritten from checkpoint, `tokens_match=true`, 81 items rotated from live export |
| collisions L1/L2/L3 | `0.975509 / 0.349022 / 0.041322` |
| occupancy | `[243, 256, 256]` |
| l1_hard_er | `19.1359` |
| P / N / conditional enrichment | `0.110609 / 0.005780 / 1.38293` |
| kernel weights | min `0.1606435`, q50 `0.7465634`, max `1.1606462`, mean `0.6714176`, drift **0.0** |

C3 gate: `allow=true`; warnings quant_error `0.13167`, effective_rank `11.5568` (diagnostics only).

## 2. Stage3 (clean MCP 4-card DDP)

| field | value |
|---|---|
| generation | `Dec-07-2026_23-23-12` |
| checkpoint sha | `26bdae43c9bcf68f2619087dbfb1d1cdfa8b5262e0fde56406d8a14796b8260a` |
| protocol | 150 epochs, seed 42, beam 20, per-rank 1024/global 4096, in-test trace |
| hits@10 / R@10 | **2,466 / 0.099548** |
| R@5 / NDCG@10 / NDCG@5 | `0.079606 / 0.073452 / 0.067095` |
| first loss L1/L2/L3/full | `12,434 / 7,654 / 1,371 / 847` |
| L2\|L1 / L3\|L2 | `0.379640 / 0.707301` |
| zero-hit share L1/L2/L3/full | `0.501938 / 0.810916 / 0.866260 / 0.900452` |
| trace rank mismatches | `0` |
| archive_binding sha | `497973e8c5637daf6f6753ce80cf09fe7f0586701970c5c06acbdd917551316d` |

## 3. Paired comparison (same 24,772 rows)

| reference | hits | Δ hits | Δ pp | win / loss rows |
|---|---:|---:|---:|---:|
| baseline #501 | 2,451 | **+15** | +0.061 | 499 / 484 |
| v11 #786 | 2,569 | **−103** | −0.416 | 398 / 501 |
| #604 | 2,611 | −145 | −0.585 | 393 / 538 |
| #579 | 2,610 | −144 | −0.581 | 387 / 531 |
| v5 #751 | 2,541 | −75 | −0.303 | 433 / 508 |
| v10 #784 | 2,428 | +38 | +0.153 | 455 / 417 |
| v9 #778 | 2,415 | +51 | +0.206 | 475 / 424 |
| v1 #741 | 2,478 | −12 | −0.048 | 462 / 474 |
| ref #739 | 2,459 | +7 | +0.028 | 457 / 450 |
| ref #647 | 2,578 | −112 | −0.452 | 419 / 531 |
| base_rq | 2,093 | +373 | +1.506 | 949 / 576 |
| R2 163 | 2,550 | −84 | −0.339 | 447 / 531 |
| R2 123 | 2,566 | −100 | −0.404 | 630 / 730 |

## 4. Stage4 / replay / R2

- Stage4: `verdict=PASS`, `archive_ready=true`, `issues=[]` (`audit_20261207T123213Z.json`).
- Independent replay: `reduction_match=true`, `sid_chain=PASS` (`REPLAY.log`).
- R2: **`r2:genrec/427/`**, 52 files (six-piece set verified by `verify_upload`); ledger key `…b512cb79cef4@…Dec-07-2026_23-23-12`.

## 5. Verdict

The v20/v21 unified kernel on graphwedge clears the frozen #501 baseline but is **103 hits below v11**, consistent
with the #830 diagnosis: the legal kernel family cannot reproduce the forbidden `K_- * K_+` L3 edge assignment.
Stage3 `test_R@10 0.09955 > 0.065`; no training rerun is permitted (§19g).
