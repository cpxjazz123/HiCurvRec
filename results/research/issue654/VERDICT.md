# Issue #654 verdict - self-tuned bandwidth

## Acceptance

| 条目 | 要求 | 实际 | 证据 | 判定 |
|---|---|---|---|---|
| 实现 | graphwedge 基线复制，机制 diff | 新树 `TIGER_2018_graphwedge_selftune_rq`; 49 tests | `PROVENANCE.json` | PASS |
| 带宽 | sigma_u k-th local; sigma_uv symmetric; fallback | sigma_full Q10/Q50/Q90/mean `2.6868/3.3210/4.4666/3.5317`; fallback `0.01179` | identity | PASS |
| 核 | c=0 -> K=1; uniform sigma -> global kernel | tests pass | `tests/test_selftune.py` | PASS |
| Stage2 | 4 rank, 1000 epochs, seed 42 | `stage2_e65dfe5e2c0f4b59928e7d64b58c12b4`; collision `0.0347712` | metrics | PASS |
| SID 准入 | allow, collision<0.4 | allow true, 0.034771 | stage3_start | PASS |
| Stage3 | 150 epochs, beam 20, same-run trace | 2,454 / 24,772 (`R@10=0.0990635`) | test_final/trace | PASS |
| Stage4 | PASS / archive_ready / issues=[] | PASS | audit_20261205T071713Z | PASS |
| R2 | 六件套 | `r2:genrec/353/` | ledger | PASS |
| 闸门 A | >=2,481 | **2,454; -27** | paired | **FAIL** |

## Paired
#501 +3; #647 -124; #650 +12; #579 -156; R2 163 -96; R2 123 -112; base_rq +361.

## First loss
L1 12,057 / L2 8,208 / L3 1,278 / full 775; conditional L2|L1 `0.354463`, L3|L2 `0.716441`, full|L3 `0.759988`.

## Verdict
Implementation is correct but gate A fails (2,454 < 2,481). The self-tuned band is essentially the open-wedge baseline (+3) and does not recover #579's two-scale gain. Retire the mechanism and return to graphwedge.
