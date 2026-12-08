# Issue #909 REPORT — K_geo v28(graphm4)全链(单卡执行,owner 授权)

## 身份与口径

| 项 | 值 |
|---|---|
| Issue | #909(锁定 SHA `0f5fd134d3`) |
| 目标树 | `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v28_rq/`(新增 `target_identity.json` 侧车) |
| 设备口径 | **单卡 A100(world_size=1,global batch 1024,infer 512)**;owner 2026-12-08 明确授权 |
| Stage2 run | `stage2_2d94de6cc26d44deb398636b1a242a05` |
| Stage3 generation | `Dec-08-2026_13-34-07` |
| SID sha256 | `01f669d4472371158afc2db79c80220c6ed94ce4e0d123c7d687b67dfd941f8d` |

> 单卡口径与四卡历史数字(`world_size=4`, global 4096)不直接可比;本报告所有对照均视为
> 单卡口径下的参考,不作为跨设备结论。

## 机制(与 #900 v28 逐位一致)

`1-r` 非负模长评分 + 中位数中性饱和:`cp=2.0+0.5·tanh(aniso)`、`cn=2.0+1.5·nm`;
`c` 仅来自 issue553 冻结 m4 标定(sha `b04467a7…`,gain `0.1163752…`),邻接 `graphm4.square_motif_adjacency`;
零曲率/零增益 `K≡1`。目标核权 min 0.7929 / q50 1.0 / max 1.2523 / mean 1.0151。

## Stage2(单卡)

- world_size=1、per-rank 1024、global batch 1024、1000 epochs、seed 42、KMeans 42;wall 191.6 s;
  final collision `0.026406`;graph ramp 500 后正常激活(epoch 736 graph_weight 0.00944)。
- SID:sha `01f669d4…`;collision `0.976920/0.367668/0.026305`;占用 `229/256/256`;
  `l1_hard_er 10.3774`;P/N `0.053367/0.005143`;conditional enrichment `4.1358` bits;gain `0.8934` bits。

## Stage3(单卡)

- gen `Dec-08-2026_13-34-07`;world_size=1、batch 1024、global 1024、infer 512、150 epochs、seed 42、beam 20;
  epoch 训练 ~8.2 s(首次编译除外),总计 ~23 min;同轮 in-test trace,`rank_mismatches=0`。
- `hits@10 1,770 / 24,772`(R@10 `0.071452`、R@5 `0.061117`、nDCG@10 `0.057058`);
  首失 L1 `15,121` / L2 `6,999` / L3 `451` / full `431`;条件 `L2|L1 0.27479`、`L3|L2 0.82994`;
  零命中 `0.61041/0.89294/0.91115/0.92855`;checkpoint sha `031e18f9…`、archive_binding `53e82f03…`。

## 对照(单卡口径,同 24,772 行)

| arm | hits | R@10 | Δ vs v28_m4 | gained/lost | L1 | L2 | L3 | full | L2\|L1 | L3\|L2 | er |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v28_m4 #909 | 1,770 | 0.0715 | 0 | — | 15,121 | 6,999 | 451 | 431 | 0.2748 | 0.8299 | 10.377 |
| v20 #828 | 2,372 | 0.0958 | −602 | 414/1,016 | 12,419 | 7,964 | 1,308 | 709 | 0.3553 | 0.7020 | — |
| #663 | 2,404 | 0.0970 | −634 | — | — | — | — | — | — | — | — |
| baseline #495 | 2,306 | 0.0931 | −536 | 452/988 | 11,932 | 8,461 | 1,288 | 785 | 0.3410 | 0.7059 | — |
| base_rq | 2,093 | 0.0845 | −323 | 473/796 | 13,845 | 7,484 | 718 | 632 | 0.3151 | 0.7915 | — |
| R2 163 | 2,550 | 0.1029 | −780 | 382/1,162 | 12,318 | 8,108 | 1,038 | 758 | 0.3490 | 0.7612 | — |
| R2 123 | 2,566 | 0.1036 | −796 | 379/1,175 | 12,117 | 8,353 | 995 | 741 | 0.3399 | 0.7687 | — |

`#663` 无 `decode_trace.npz`(TRACE_MISSING),只给命中数,不给配对/逐层指标。

## Stage4 与 R2

- `audit_20261208T030049Z.json`:`PASS`、`archive_ready=true`、`issues=[]`(mode single-gpu)。
- R2 `r2:genrec/443/`(52 文件,six-piece 齐全;item_sids/ckpt/trace/table sha 与本地一致)。

## 结论

- 单卡全链完成,绝对门禁 `R@10 > 0.065` 通过;但与四卡 m4 参照(2,306–2,404)相差 536–634 hits,
  属 global batch 1024 vs 4096 的口径差异,不构成跨设备结论。
