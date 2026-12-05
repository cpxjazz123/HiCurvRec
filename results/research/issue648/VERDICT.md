# Issue #648 verdict - gate B

## Acceptance

| 条目 | 要求 | 实际 | 证据 | 判定 |
|---|---|---|---|---|
| 实现 | 从 graphcoord m3 基线复制，v2 原样移植，model 不变 | 新树 `TIGER_2018_graphm3_overlapdamp_v2_rq`；54 tests | `PROVENANCE.json` | PASS |
| 零曲率等价 | β=0 时数组/SID 等于冻结 m3 路径 | raw/coords/mu/sd/valid/item_ids/content_digest 全部相等 | `build_target.py` | PASS |
| 核审计 | m3 真实核不超过 base | min 1.000058<=1.000063；max 1.089898<=1.094065；weight mean 1.048225<=1.050064 | identity | PASS |
| Stage2 | 4 rank, 1000 epochs, seed 42 | run `stage2_f88cef28418246508711dca3c7fe1d03`；collision 0.078714 | stage2 metrics | PASS |
| SID 准入 | allow，collision<0.4 | allow true，0.078714 | stage3_start | PASS |
| Stage3 | 150 epochs, beam 20, same run trace | 2,301 / 24,772，R@10 0.0928871 | test_final/trace | PASS |
| Stage4 | PASS / archive_ready / issues=[] | PASS | audit_20261205T053410Z | PASS |
| R2 | 六件套 | `r2:genrec/348/` | ledger | PASS |
| 闸门 B | >=2,468 | **2,301; -167** | paired | **FAIL** |

## Mechanism branch on m3
- curvatures `[0.591746, 0.543259, 0.510909, 0.381336]`, all positive; `beta_minus=0`, `beta_plus=0.0952248`; spherical damping is active.
- Jaccard Q10/Q50/Q90/mean `0.007463/0.027027/0.072202/0.035143`.
- `kernel_sph_min/max/mean = 1.0000583/1.0898983/1.0482253`; `kernel_weight_mean=1.0482253`.

## Paired deltas
- vs #488: -167 (-0.674 pp), gained 363 / lost 530.
- vs #579 m3: -65; vs #631: -62; vs #634: +52; vs #637: -14.
- vs R2 163: -249; vs R2 123: -265; vs base_rq: +208.

## First-loss
L1 12,295 / L2 8,069 / L3 1,166 / full 941; conditional L2|L1 0.353290, L3|L2 0.735481, full|L3 0.709747. Zero-hit shares: L1 0.4963, L2 0.3257, L3 0.0471, full 0.0380.

## Decision
Zero implementation defects are confirmed: the β=0 path is bit-identical to the frozen m3 target builder, the kernel is a strict lower bound of the m3 base kernel, tests/grad/DDP pass, Stage4 passes. On the frozen test set the mechanism yields 2,301 hits, 167 below #488; therefore **the mechanism does not pass gate B / stage one**. Per the issue, return to `graphwedge` and do not stack another mechanism in this issue.
