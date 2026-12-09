# Issue #971 CONTRACT — graphffl v39 核强度阻尼(禁训)

- issue: #971,body sha256 `89d208414e3551a9b0b2f85b3174375a269e0702b15bbb061e416e1006a1579e`
- 基线 Git SHA:`6219580820937697ca3fd7565cf4492fa587cd50`
- INFRA_MODE: **FROZEN**;未改 `tools/`、`stage3_T5Train/`、`assets/`。
- **严禁** Stage2/SID/Stage3/Stage4:本 Issue 未启动任何训练。

## 验收清单

| # | 判据 | 阈值 | 证据 |
|---|---|---|---|
| C1 | 从冻结 ffl 树逐文件复制 | 16 源 + 7 新增 | `COPY_MANIFEST.json` |
| C2 | `model/*.py`、`graphffl.py`、`graphcoord*` 零 diff | 逐字节 | 单测 + manifest |
| C3 | `g=0` 与 `β=0` 逐位等价冻结 builder | 含 `content_digest` | 单测 |
| C4 | `β=1` 核等于 v37 | kernel min/q50/max/mean | 单测 |
| C5 | β 单调、正定有界、去自环 | — | 单测 |
| C6 | 目标统计记录 | valid/edges/asym | `DIAGNOSIS.json` |
| C7 | **目标谱 effective rank > 4.24** | `> 4.2402533` | **未达成:`4.2325441`** |
| C8 | 变异/DDP/CUDA/守卫 | ≥5 / world=4 / A100 / guard | 日志 |

C7 未达成 → 按 Issue 正文"若未改善,记录并停止,不进入第二段"执行。
