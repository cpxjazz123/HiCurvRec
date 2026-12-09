# Issue #972 CONTRACT — graphffl v40 对称化曲率目标(禁训)

- issue: #972,body sha256 `da19faea4879d06945a7f3cd2bd23efafe2bd140ed510070eece37a90c5898c1`
- 基线 Git SHA:`4926ac1fc5450c4781157506c1295b9d01fcc860`
- INFRA_MODE: **FROZEN**;未改 `tools/`、`stage3_T5Train/`、`assets/`。
- **严禁** Stage2/SID/Stage3/Stage4:本 Issue 未启动任何训练。

## 验收清单

| # | 判据 | 阈值 | 证据 |
|---|---|---|---|
| C1 | 从冻结 ffl 树逐文件复制 | 16 源 + 7 新增 | `COPY_MANIFEST.json` |
| C2 | `model/*.py`、`graphffl.py`、`graphcoord*` 零 diff | 逐字节 | 单测 + manifest |
| C3 | `g=0` 逐位等价冻结 builder | 含 `content_digest` | 单测 |
| C4 | 对称算子 | `(a_k-a_k^T).nnz == 0`,零对角 | 单测 + identity `asymmetric_edges=0` |
| C5 | 目标 valid | `7,432` | identity |
| C6 | **有效秩 > 10** | `> 10` | **`31.226869`** |
| C7 | 变异/DDP/CUDA/守卫 | ≥5 / world=4 / A100 / guard | 日志 |
