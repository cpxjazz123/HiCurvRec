# Issue #663 verdict - m4 migration

## Acceptance

| 条目 | 要求 | 实际 | 证据 | 判定 |
|---|---|---|---|---|
| 实现 | 从 graphcoord m4 基线复制，v2 原样移植 | 新树 `TIGER_2018_graphm4_overlapdamp_v2_rq`; 50 tests | `PROVENANCE.json` | PASS |
| 零曲率等价 | β=0 数组等于 `graphm4.build_arrays` | raw/coords/mu/sd/valid/item_ids/content_digest 全等 | `build_target.py` | PASS |
| 核审计 | 球面核非负/有界 | min `1.01179`，max `1.05848`，mean `1.03334`；weight mean `1.03334` | identity | PASS |
| Stage2 | 4 rank, 1000 epochs, seed 42 | `stage2_a11de57175f94d33bc3e3bb55e5cd13b`; collision `0.0328563` | metrics | PASS |
| SID 准入 | allow, collision<0.4 | allow true, 0.032856 | stage3_start | PASS |
| Stage3 | 150 epochs, beam 20, same-run trace | 2,404 / 24,772 (`R@10=0.0970451`) | test_final/trace | PASS |
| Stage4 | PASS / archive_ready / issues=[] | PASS | audit_20261205T083159Z | PASS |
| R2 | 六件套 | `r2:genrec/354/` | ledger | PASS |
| 阶段二判定 | >=2,306 | **2,404; +98** | paired | **PASS / positive gain** |

## Mechanism on m4
- curvatures `[0.060445, 0.308802, 0.069431, 0.515110]`; `beta_minus=0`, `beta_plus=0.059946`.
- Jaccard Q10/Q50/Q90/mean `0.002271/0.009996/0.109195/0.034977`.
- Kernel min/max/mean `1.01179/1.05848/1.03334`; weight mean `1.03334`.

## Paired
#495 +98 (+0.3956 pp), gained 454 / lost 356; #647 -174; #579 -206; #501 -47; R2 163 -146; R2 123 -162; base_rq +311.

## First loss
L1 11,858 / L2 8,575 / L3 1,176 / full 759; conditional L2|L1 `0.335992`, L3|L2 `0.728970`, full|L3 `0.760038`. Zero-hit shares: L1 `0.4787`, L2 `0.3462`, L3 `0.0475`, full `0.0306`.

## Decision
Zero implementation defects; the v2 mechanism gives **+98 hits over the frozen 4-ring baseline**, so the m4 motif passes stage two with positive gain. Proceed to `graphffl` in the next round.
