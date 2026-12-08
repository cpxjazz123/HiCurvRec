## #909 第二段全链完成 — K_geo v28(graphm4),单卡执行

**判定:`PASS`(单卡口径)。** owner 指示本地仅 1 张 A100,按单卡完成;Stage2 → SID 准入 → Stage3 →
Stage4 → R2 全链跑通。Stage3 `test_R@10 = 0.071452`(1,770 / 24,772)> 仓库绝对门禁 `0.065`;
Stage4 `PASS`、`archive_ready=true`、`issues=[]`;R2 `r2:genrec/443/` 52 文件。
**单卡(global batch 1024)与四卡历史(global 4096)不直接可比**,对照仅作参考。

| 阶段 | 结果 |
|---|---|
| 目标 | sha `61718b9f…`;kernel min 0.7929 / q50 1.0 / max 1.2523 / mean 1.0151;侧车 `target_identity.json` |
| Stage2 | run `stage2_2d94de6cc26d44deb398636b1a242a05`;world=1、batch 1024、global 1024、1000 epochs、seed 42;wall 191.6 s;collision 0.026406;`l1_hard_er 10.3774` |
| 准入 | `allow=true`;collision `0.026305`、quant `0.098702`、effective rank `10.517`(仅告警) |
| Stage3 | gen `Dec-08-2026_13-34-07`;world=1、batch 1024、global 1024、infer 512、150 epochs、seed 42、beam 20;ckpt sha `031e18f9…`;in-test trace,`rank_mismatches=0` |
| Stage4 | `PASS`,`archive_ready=true`,`issues=[]`(`audit_20261208T030049Z.json`) |
| R2 | `r2:genrec/443/`(52 文件,six-piece 齐全) |

**对照(同 24,772 行,单卡口径)**:v28_m4 1,770(R@10 0.0715)/ v20 #828 2,372(-602)/
#663 2,404(-634,trace 缺失)/ baseline #495 2,306(-536)/ base_rq 2,093(-323)/ R2 163 2,550(-780)/
R2 123 2,566(-796)。

**逐层首失**:L1 15,121 / L2 6,999 / L3 451 / full 431;条件 `L2|L1 0.2748`、`L3|L2 0.8299`;
零命中 `L1 0.6104 / L2 0.8929 / L3 0.9111 / full 0.9285`。
单卡 global 1024 下命中数显著低于四卡参照,属设备口径差异,不作跨设备结论;若需正式四卡对照,
待宿主机恢复 ≥4 GPU 后按四卡协议重跑(本结果保留为单卡诊断与协议证据)。

证据:`results/research/issue909/`(CONTRACT/RUN_LOG/STAGE2_METRICS/SID_ADMISSION/STAGE3_ANALYSIS/
STAGE4_COMPARE/POST_STAGE3 与全部命令日志);R2 `r2:genrec/443/`。
