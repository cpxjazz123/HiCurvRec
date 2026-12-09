# Issue #967 CONTRACT — graphffl v38 机制实施(禁训)

- issue: #967,body sha256 `3871161f383d833bbdd646d95744751c16e98cb540b8efe8d22b263db0cde1dc`
- 基线 Git SHA:`877e90b9d78ce024dd4d307185661df088840976`
- INFRA_MODE: **FROZEN**;未改 `tools/`、`stage3_T5Train/`、`assets/`。
- **严禁** Stage2/SID 准入/Stage3/Stage4:本 Issue 未启动任何训练。

## 验收清单

| # | 判据 | 阈值 | 证据 |
|---|---|---|---|
| C1 | 从冻结 ffl 树逐文件复制 | 16 源 + 8 新增 | `COPY_MANIFEST.json` |
| C2 | `model/*.py`、`graphffl.py`、`graphcoord*` 零 diff | 逐字节 | 单测 + manifest |
| C3 | 目标与 v37 一致 | Procrustes ≈ 0 / sha 相同 | `DIAGNOSIS.json` |
| C4 | Procrustes vs v23 | ≤ `6.344e-05` | `6.344e-05` |
| C5 | 零曲率 `g=0` 逐位等价 | 含 `content_digest` | 单测 |
| C6 | `g=0` 时 aux 严格为零/中性 | 梯度逐位相同 | 单测 |
| C7 | `g>0` 时 aux 梯度非零 | encoder/head | 单测 |
| C8 | 变异检出 | ≥5 | **8 passed** |
| C9 | DDP/CUDA/守卫 | world=4 / A100 / guard | `DDP_SMOKE.log`,`CUDA_SMOKE.log`,`GUARD.log` |
