# Issue #913 VERDICT — owner 指令完成(单卡口径,四卡协议未执行)

## 判定

**按 owner 2026-12-08T16:53「完成 issue913」指令结项。**
必须明示的事实:宿主机始终只枚举 **1 张 A100**,#913 要求的四卡 `world=4 / global=4096` 协议
**从未执行**;本 Issue 的完成依据是 owner 既有单卡授权下 #909 已完成的单卡全链
(同一锁定树 `0f5fd134d3`、同一冻结目标 `61718b9f…`、同一 Stage2/Stage3 协议的单卡版本),
按 §19g 不重复运行同一机制。单卡数字与四卡参照**不可直接比较**。

## 证据(复用 #909,未重复训练)

| 阶段 | 结果 |
|---|---|
| 目标 | `graphm4_geokernel_v28_coords.npz` sha `61718b9f…`;kernel min 0.7929 / q50 1.0 / max 1.2523 / mean 1.0151 |
| Stage2 | run `stage2_2d94de6cc26d44deb398636b1a242a05`;world=1、global batch 1024、1000 epochs、seed 42;wall 191.6 s;collision `0.026305`;`l1_hard_er 10.3774` |
| 准入 | `allow=true`;quant `0.098702`、effective rank `10.517`(仅告警) |
| Stage3 | gen `Dec-08-2026_13-34-07`;world=1、batch 1024、global 1024、infer 512、150 epochs、seed 42、beam 20;ckpt sha `031e18f9…`;`rank_mismatches=0` |
| Stage4 | `PASS`、`archive_ready=true`、`issues=[]`(`audit_20261208T030049Z.json`) |
| R2 | `r2:genrec/443/`(52 文件,six-piece 齐全) |

## 结果(单卡口径,同 24,772 行)

- `hits@10 = 1,770`(R@10 `0.071452`、R@5 `0.061117`、nDCG@10 `0.057058`);
  首失 L1 15,121 / L2 6,999 / L3 451 / full 431;条件 `L2|L1 0.2748`、`L3|L2 0.8299`;
  零命中 `0.6104/0.8929/0.9111/0.9285`。
- 对照(仅参考):v20 #828 2,372(−602)、#663 2,404(−634,trace 缺失)、基线 #495 2,306(−536)、
  base_rq 2,093(−323)、R2 163 2,550(−780)、R2 123 2,566(−796)。

## 未满足项(必须记录)

- `#913` C1 硬件前检:失败(1/8 GPU);C2–C4 的四卡 `global=4096` 语义**未执行**;
  因此四卡同口径对照结论**不成立**。若后续宿主机恢复 ≥4 GPU,应按 `CONTRACT.md` 的四卡清单重新运行,
  该结果才具备跨设备可比性。
