# Issue #901 CONTRACT — K_geo v28 第二段全链实跑（graphwedge，锁定 7e5d0decac）

## 0. 冻结身份

| 项 | 值 |
|---|---|
| Issue | #901 |
| 标题 | 【图结构监督迭代】第二段：授权完整运行 Stage2/3/4 全链 — K_geo v28 非负曲率模长加权与高动态范围统一核（graphwedge，锁定 SHA 7e5d0decac） |
| 正文 sha256 | `e185ec687c8950fdc58e6058017b332561a0200da3ab673e50215a2367523bb4` |
| 锁定实施 SHA | `7e5d0decac`（`stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v28_rq/`，工作树与该 SHA 零 diff） |
| 冻结时间 | 2026-12-08（本地 +11） |

## 1. 模式与授权

- `INFRA_MODE = FROZEN`：只使用既有 launcher/MCP/Stage4/R2 通道，不改 `tools/`、不改机制代码、不改 `model/*.py`。
- 本 Issue **授权训练**：Stage2 4 卡 1000 epochs + Stage3 4 卡 150 epochs；§19g 单次正式运行，无消融/调参/多种子。
- 锁定文件禁改：`geokernel_v28_wedge.py`、`curvdiff_v28.py`、`zero_diag_v28.py`、`graphcoord.py`、`graphwedge.py`、`model/*.py`。

## 2. 验收清单

| 编号 | 原文要求 | 判据 | 阈值 | 输出 |
|---|---|---|---|---|
| C1 | 目标坐标生成 + 核权审计 | `scripts/build_target_v28.py`；记录 target sha/digest、`kernel_min/q50/max/mean/enhanced_share/damped_share`、valid | 文件存在且 identity 校验通过；核权有限正定 | `results/research/issue900/` + `issue901/TARGET_AUDIT.json` |
| C2 | Stage2 全链 | 4 GPU、world=4、per-rank=1024、grad accum=1、global 4096、1000 epochs、seed 42、KMeans random_state=42；四 rank 日志；SID SHA/三层碰撞/占用/P/N/C/`l1_hard_er` 非 null | 1000 epochs 完成；SID 导出；指标齐全 | `results/stage2_RQ-VAE/...`；`issue901/STAGE2_METRICS.json` |
| C3 | SID 准入 | 既有闸门输出 `allow` 与数值 | 拒绝即停 | `issue901/SID_ADMISSION.json` |
| C4 | Stage3 全链 | 洁净 MCP 4 卡 DDP、per-rank 1024/global 4096、150 epochs、seed 42、beam 20、同轮 in-test beam、无 replay；归档完整 | final test 产物齐全；Stage4 可审计 | `results/stage3_T5Train/<ARM>/` |
| C5 | Stage4 + R2 | `verdict=PASS`、`archive_ready=true`、`issues=[]`；R2 六件套 | 全部满足 | Stage4 JSON；R2 ledger |
| C6 | 对照报告 | 同 24,772 行 Recall@10、配对差/行级互换、首失、条件、`er`、逐层零命中；对照 2,451 / 2,497 / 2,537 / 2,611 / 2,610 / 2,093 / 2,550 / 2,566 | 可复算 | `issue901/STAGE3_ANALYSIS.json`/`VERDICT.md` |
| C7 | 锁 SHA/无越界 | 代码 diff、协议、无 replay | 零 diff；协议一致 | `issue901/` |

## 3. 执行顺序

1. 校验锁 SHA/工作树 → 构建 v28 coords/identity → 核权审计。
2. `stage2_start` → 轮询 `stage2_status` → 四 rank 日志与 SID 产物。
3. SID 指标与准入 → `stage3_start` → 轮询 → final test 产物。
4. `stage4_audit` → R2 归档 → 对照报告。
5. 提交推送、评论并关闭。

## 4. 对照基线（issue 原文）

- `baseline_ref(graphwedge) = 2,451`（#501）
- `K_geo v22 #836 = 2,497`（R2 428）
- `K_geo v27 #898 = 2,537`（R2 438）
- `graphcoord_curvature` 最优参照 `#604 = 2,611` / `#579 = 2,610`
- `base_rq = 2,093`、`R2 163 = 2,550`、`R2 123 = 2,566`
