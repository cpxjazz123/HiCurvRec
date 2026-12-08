# Issue #909 VERDICT — K_geo v28 迁移(graphm4)全链,单卡执行

## 判定

**PASS(单卡口径)。** 在 owner 授权的单卡环境(GPU 0,world_size=1,global batch 1024)下完成
Stage2 → SID 准入 → Stage3 → Stage4 → R2 全链:
Stage3 `test_R@10 = 0.071452`(1,770 / 24,772)> 仓库绝对门禁 `0.065`;Stage4 `PASS`,
`archive_ready=true`、`issues=[]`;R2 `r2:genrec/443/`(52 文件,six-piece 齐全)。
**单卡数字与四卡历史(global 4096)不直接可比**,对照表仅作参考。

## 验收对账

| # | 要求 | 结果 |
|---|---|---|
| C1 | 目标核对 | `graphm4_geokernel_v28_coords.npz` sha `61718b9f…`;identity 校验通过;kernel min 0.7929 / q50 1.0 / max 1.2523 / mean 1.0151;新增侧车 `target_identity.json` |
| C2 | Stage2 全链(单卡) | run `stage2_2d94de6cc26d44deb398636b1a242a05`;world=1、per-rank 1024、global 1024、1000 epochs、seed 42、KMeans 42;wall `191.6 s`;final collision `0.026406`;四阶段日志与 completion receipt 齐全 |
| C3 | SID 准入 | `allow=true`;collision `0.026305`、quant `0.098702`、effective rank `10.517`(仅告警) |
| C4 | Stage3 全链(单卡) | gen `Dec-08-2026_13-34-07`;world=1、batch 1024、global 1024、infer 512、150 epochs、seed 42、beam 20;同轮 in-test trace,`rank_mismatches=0`;ckpt sha `031e18f9…`、archive_binding `53e82f03…` |
| C5 | Stage4 + R2 | `PASS`、`archive_ready=true`、`issues=[]`(`audit_20261208T030049Z.json`);R2 `r2:genrec/443/`,52 文件 |
| C6 | 对照报告 | `STAGE4_COMPARE.json`:同 24,772 行 Recall@10、配对差/行级互换、首失、条件、`er`、零命中 |

## 关键数字

- Stage2 SID:sha `01f669d4…`;collision `0.976920/0.367668/0.026305`;占用 `229/256/256`;
  `l1_hard_er 10.3774`;P/N `0.053367/0.005143`;conditional enrichment `4.1358` bits;gain `0.8934` bits。
- Stage3:hits@10 `1,770 / 24,772`(R@10 `0.071452`、R@5 `0.061117`、nDCG@10 `0.057058`);
  首失 L1 `15,121` / L2 `6,999` / L3 `451` / full `431`;条件 `L2|L1 0.27479`、`L3|L2 0.82994`;
  零命中 `0.61041/0.89294/0.91115/0.92855`。
- 对照(单卡口径):v20 #828 2,372(−602)、#663 2,404(−634,trace 缺失)、基线 #495 2,306(−536)、
  base_rq 2,093(−323)、R2 163 2,550(−780)、R2 123 2,566(−796)。

## 结论

- 单卡全链协议完整、证据齐全,绝对门禁 `R@10 > 0.065` 通过;但 global batch 缩小到 1024 后,
  命中数显著低于所有四卡参照,属于设备口径差异,**不作为跨设备科学结论**。
- 按 §19g 单次运行定论;待宿主机恢复 ≥4 GPU 后若需正式四卡对照,应重新按四卡协议运行(本结果保留为单卡诊断)。
