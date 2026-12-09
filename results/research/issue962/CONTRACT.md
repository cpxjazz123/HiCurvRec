# Issue #962 CONTRACT — graphffl v37 机制实施(禁训)

- issue: #962 `【图结构监督迭代】第一段：graphffl v37 机制实施（禁训）— 有向形状诊断并对齐 #683/v23，目标 S_single 2,079`
- body sha256: `2cb834aed761c809e1259fd7423e32239bb8bc133f501a41ae5d1a57a0505ca4`
- 基线 Git SHA: `2e800e999e488c8b0b068b3ebcdf7c4cc9fed788`
- INFRA_MODE: **FROZEN**。只改候选树,不改 `tools/`、`stage3_T5Train/`、`assets/`。
- **严禁** Stage2/SID 准入/Stage3/Stage4:本 Issue 未启动任何训练。

## 验收清单(机械可判)

| # | 判据 | 阈值 | 证据 |
|---|---|---|---|
| C1 | 从冻结 ffl 树逐文件复制 | 16 源文件,新增 7 个 | `COPY_MANIFEST.json` |
| C2 | `model/*.py` 逐字节一致 | 4/4 | `COPY_MANIFEST.json` |
| C3 | 零曲率 `g=0` 与 `graphffl.build_arrays` 逐位相等 | 含 `content_digest` | `tests/test_geokernel_v37_ffl.py` |
| C4 | 核 `K>0` 有界有限、无自环、有向不对称保留 | min `0.820345` / max `1.195005` | `DIAGNOSIS.json` |
| C5 | 存序 CSR 赋权(不重排) | indptr/indices 不变 | 同上测试 |
| C6 | 目标形状对齐最佳可实现参照 v23 | Procrustes `< 0.05` | **`6.344e-05`** |
| C7 | #683 静态对齐不可达需解释 | 解释成立 | `FFL_SHAPE_DIAGNOSIS.md` §3 |
| C8 | 全量测试 + 5+ 变异 + DDP/CUDA + 守卫 | 55 passed / 6 / OK / 4 | 日志 |
