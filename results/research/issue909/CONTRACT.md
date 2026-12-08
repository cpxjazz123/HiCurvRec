# Issue #909 CONTRACT — K_geo v28(graphm4)第二段全链实跑(锁定 0f5fd134d3)

## 0. 冻结身份

| 项 | 值 |
|---|---|
| Issue | #909 |
| 标题 | 【图结构监督迭代】第二段:授权完整运行 Stage2/3/4 全链 — 锁定 K_geo v28 统一核横向迁移至 graphm4(锁定 SHA 0f5fd134d3) |
| 正文 sha256 | `b89c9fc7e4950ef4d589796e05da8250cdab7513c6c9bf28a300c6bca08a52bb` |
| 锁定实施 SHA | `0f5fd134d3`(`stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v28_rq/`,工作树零 diff) |
| 冻结时间 | 2026-12-08(本地 +11) |

## 1. 模式与授权

- `INFRA_MODE = FROZEN`:只使用既有 launcher/MCP/Stage4/R2;不改 `tools/`、不改机制代码、不改 `model/*.py`。
- 本 Issue 授权单次完整 Stage2(1000 epochs)+ Stage3(150 epochs);§19g 单次正式运行,无消融/调参/多种子。
- 锁定文件禁改:`geokernel_v28_m4.py`、`curvdiff_m4.py`、`zero_diag_m4.py`、`graphcoord.py`、`graphm4.py`、`model/*.py`。

## 2. 验收清单

| # | 要求 | 判据 | 输出 |
|---|---|---|---|
| C1 | 目标核对 | 冻结 `graphm4_geokernel_v28_coords.npz` sha `61718b9f…`,identity 校验;kernel 分布 | `TARGET_AUDIT.json` |
| C2 | Stage2 4 卡全链 | world=4、per-rank 1024、grad accum 1、global 4096、1000 epochs、seed 42、KMeans 42;四 rank 日志;SID SHA/三层碰撞/占用/P-N-C/`l1_hard_er` 非 null | `STAGE2_METRICS.json` |
| C3 | SID 准入 | 既有闸门 `allow` 与数值 | `SID_ADMISSION.json` |
| C4 | Stage3 4 卡 150 epochs | world=4、batch 1024/process、global 4096、150 epochs、seed 42、beam 20;同轮 in-test beam,无 replay | `results/stage3_T5Train/<ARM>/` |
| C5 | Stage4 + R2 | `verdict=PASS`、`archive_ready=true`、`issues=[]`;R2 六件套 | Stage4 JSON;ledger |
| C6 | 对照报告 | 同 24,772 行;对照 **graphm4 基线 2,306** / v20 2,372 / #663 2,404 / base_rq 2,093 / R2 163 2,550 / R2 123 2,566 | `STAGE3_ANALYSIS.json`/`STAGE4_COMPARE.json` |
| C7 | 锁 SHA/无越界 | 代码 diff、协议、无 replay | `issue909/` |

## 3. 对照基线(issue 原文)

`baseline_ref(graphm4) = 2,306`(#495)、`K_geo v20(统一核) #828 = 2,372`、`#663 = 2,404`、
`base_rq = 2,093`、`R2 163 = 2,550`、`R2 123 = 2,566`。

## 5. Owner 授权更新(2026-12-08,单卡环境)

- 本地宿主机当前只枚举 1 张 A100(`nvidia-smi -L` 仅 GPU 0);owner 明确指示:
  **按单卡模式完成本 Issue,框架支持单卡**。
- 执行口径:Stage2 单卡(GPU 0,world_size=1,per-rank 1024)、Stage3 单卡(per-rank 1024);
  记录实际 global batch 与设备数,结论按单卡口径标注,不与四卡历史数字作直接可比结论。
- 训练、SID 导出、准入、Stage3/Stage4/R2 流程与冻结协议保持不变;仅设备数由 owner 授权调整。
