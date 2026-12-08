# Issue #905 CONTRACT — K_geo v30 第二段全链实跑(graphwedge,锁定 45a7ad236f)

## 0. 冻结身份

| 项 | 值 |
|---|---|
| Issue | #905 |
| 标题 | 【图结构监督迭代】第二段:授权完整运行 Stage2/3/4 全链 — K_geo v30 稳峰强阻尼保 L1 统一核(graphwedge,锁定 SHA 45a7ad236f) |
| 正文 sha256 | `c3c7426bf5ed88f35b4c0897a441e0e57490d65d2e6fc2ecf030234520d77b23` |
| 锁定实施 SHA | `45a7ad236f`(目标树工作树零 diff) |
| 冻结时间 | 2026-12-08(本地 +11) |

## 1. 模式与授权

- `INFRA_MODE = FROZEN`:只使用既有 launcher/MCP/Stage4/R2 通道,不改 `tools/`、不改机制代码、不改 `model/*.py`。
- 本 Issue 授权单次完整 Stage2(1000 epochs)+ Stage3(150 epochs);§19g 单次正式运行,无消融/调参/多种子。
- 锁定文件禁改:`geokernel_v30_wedge.py`、`curvdiff_v30.py`、`zero_diag_v30.py`、`graphcoord.py`、`graphwedge.py`、`model/*.py`。

## 2. 验收清单

| 编号 | 要求 | 判据 | 输出 |
|---|---|---|---|
| C1 | 目标坐标/核权核对 | 冻结 `graphwedge_geokernel_v30_coords.npz` sha `58fc9996…`,identity 校验;kernel 分布 | `TARGET_AUDIT.json` |
| C2 | Stage2 4 卡全链 | world=4、per-rank 1024、grad accum 1、global 4096、1000 epochs、seed 42、KMeans 42;四 rank 日志;SID SHA/三层碰撞/占用/P-N-C/`l1_hard_er` 非 null | `STAGE2_METRICS.json` |
| C3 | SID 准入 | 既有闸门 `allow` 与数值 | `SID_ADMISSION.json` |
| C4 | Stage3 4 卡 150 epochs | world=4、batch 1024/process、global 4096、150 epochs、seed 42、beam 20;同轮 in-test beam,无 replay;完整 trace | `results/stage3_T5Train/<ARM>/` |
| C5 | Stage4 + R2 | `verdict=PASS`、`archive_ready=true`、`issues=[]`;R2 六件套 | Stage4 JSON;`r2_ledger.json` |
| C6 | 对照报告 | 同 24,772 行 Recall@10、配对差/行级互换、首失、条件、`er`、逐层零命中;对照 2,451 / 2,497 / 2,537 / 2,573 / **2,402** / 2,611 / 2,610 / 2,093 / 2,550 / 2,566 | `STAGE3_ANALYSIS.json`/`STAGE4_COMPARE.json` |
| C7 | 锁 SHA/无越界 | 代码 diff、协议、无 replay | `issue905/` |

## 3. 对照基线(issue 原文)

`2,451`(#501)、`v22 #836 = 2,497`、`v27 #898 = 2,537`、`v28 #901 = 2,573`、`v29 #903 = 2,402`、
`#604 = 2,611` / `#579 = 2,610`、`base_rq = 2,093`、`R2 163 = 2,550`、`R2 123 = 2,566`。
