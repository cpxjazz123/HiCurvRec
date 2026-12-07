# Issue #898 CONTRACT — K_geo v27 第二段全链实跑（graphwedge，锁定 c564e27248）

## 0. 冻结身份

| 项 | 值 |
|---|---|
| Issue | #898 |
| 标题 | 【图结构监督迭代】第二段：授权完整运行 Stage2/3/4 全链 — K_geo v27 中位数中性去截断统一核（graphwedge，锁定 SHA c564e27248） |
| 正文 sha256 | `e50379216e7557707136e7319f34985e8e883677aa8d70bdec6af03884abe082` |
| 锁定实施 SHA | `c564e27248`（`stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v27_rq/`，工作树与该 SHA 零 diff） |
| 冻结时间 | 2026-12-08（本地 +11） |

## 1. 模式与授权

- `INFRA_MODE = FROZEN`：只使用既有 launcher/MCP/Stage4/R2 通道，不改 `tools/`、不改机制代码、不改 `model/*.py`。
- 本 Issue **授权训练**：Stage2 4 卡 1000 epochs + Stage3 4 卡 150 epochs；严格按 §19g：单次正式运行，无消融、无调参、无多种子。
- 锁定文件禁改：`geokernel_v27_wedge.py`、`curvdiff_v27.py`、`zero_diag_v27.py`、`graphcoord.py`、`graphwedge.py`、`model/*.py`。

## 2. 验收清单

| 编号 | 原文要求 | 判据 | 阈值 | 输出 |
|---|---|---|---|---|
| C1 | 目标坐标生成 + 核权审计 | 运行 `scripts/build_target_v27.py`；记录 `target_sha256`、`content_digest`、`kernel_min/q50/max/mean/enhanced_share/damped_share`、`median_neutral`、valid | 文件存在且 identity 校验通过；核权有限正定 | `results/research/issue897/` + `issue898/TARGET_AUDIT.json` |
| C2 | Stage2 全链 | 4 GPU DDP、world=4、per-rank=1024、grad accum=1、global 4096、1000 epochs、seed 42、KMeans random_state=42；四 rank 日志；SID SHA/三层碰撞/逐层占用/P/N/C/`l1_hard_er` 非 null | 训练完成 1000 epochs；SID 导出成功；指标齐全 | `results/stage2_RQ-VAE/<ARM>/`；`issue898/STAGE2_METRICS.json` |
| C3 | SID 准入闸门 | 运行既有闸门输出 `allow` 与数值（三层碰撞率等） | 拒绝即停；allow 才进入 Stage3 | `issue898/SID_ADMISSION.json` |
| C4 | Stage3 全链 | 洁净 MCP 4 卡 DDP、per-rank=1024/global=4096、T5 同架构 150 epochs、seed 42、beam 20、同一次运行逐步 beam、无 replay；完整归档 `archive_binding`/`stage3_checkpoint_sha256`/`predictions/`/`decode_trace.npz`/`decode_trace_manifest.json`/`decode_trace_table.csv`/`meta.json` | 训练完成；final test 产物齐全；Stage4 可审计 | `results/stage3_T5Train/<ARM>/` |
| C5 | Stage4 + R2 | `stage4_audit` 的 `verdict=PASS`、`archive_ready=true`、`issues=[]`；R2 六件套归档 | 全部满足 | Stage4 审计 JSON；R2 ledger |
| C6 | 对照报告 | 同 24,772 行 Recall@10、配对差/行级互换、L1/L2/L3/full-SID 首失、条件 L2\|L1、L3\|L2、`er`、逐层零命中占比；对照 baseline_ref(graphwedge)=2,451、v22=2,497、#604=2,611、#579=2,610、base_rq=2,093、R2 163=2,550、R2 123=2,566 | 数字可从原始产物复算 | `issue898/COMPARISON.json`/`VERDICT.md` |
| C7 | 锁定与无越界 | 代码 diff、Seed/epoch/beam 审计、无 replay | 零 diff；协议一致 | `issue898/` 证据 |

## 3. 执行顺序

1. 校验锁 SHA/工作树干净 → 构建 v27 coords/identity → 核权审计。
2. `stage2_start`（MCP）→ 轮询 `stage2_status`（≤60s/次）→ 四 rank 日志与 SID 产物。
3. SID 指标与准入闸门 → `stage3_start`（MCP）→ 轮询 `stage3_status` → final test 产物。
4. `stage4_audit`（MCP）→ R2 归档（`results/research/issue139/upload_stage3.py`）→ 对照报告。
5. 提交推送、评论并关闭。

## 4. 对照基线（issue 原文）

- `baseline_ref(graphwedge) = 2,451`（#501）
- `K_geo v22 #836 = 2,497`（R2 428）
- `graphcoord_curvature` 最优参照 `#604 = 2,611` / `#579 = 2,610`
- `base_rq = 2,093`、`R2 163 = 2,550`、`R2 123 = 2,566`
