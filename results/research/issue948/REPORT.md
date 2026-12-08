# Issue #948 REPORT — graphm3 v33 实施修复(恢复冻结 graphcoord)

## 结论

**PASS(修复完成)**。`graphcoord.py` 已从冻结基线 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`
逐字节恢复(sha `f29fb0be…`,`graphcoord_zero_diff=true`);v33 只保留 **alpha-gated centering** 形状
(`z_bal = z - alpha*q50(z)`;m3 `alpha=0` → 不居中),未从 v23 复制任何框架文件。

## 修复项

| # | 要求 | 结果 |
|---|---|---|
| 1 | 恢复冻结 `graphcoord.py` | 逐字节一致(`f29fb0be…`),无 v23 版本残留 |
| 2 | 只保留 alpha-gated centering | v33 核模块保留;`model/*.py` 4/4 逐字节一致;`train_rqvae.py` 仅身份/接线 |
| 3 | 零曲率严格等价 | `g=0`/零曲率 → `K≡1`,与冻结 `graphm3.build_arrays` **逐位相等**,含 `content_digest` |
| 4 | 目标差异如实记录 | v33 目标 vs v23 Procrustes **`0.353003`**,来自冻结 graphcoord 的退化子空间旋转,属允许 lineage 差异 |
| 5 | 单测 | 74 passed,含 alpha=0 不居中、alpha>0 居中、alpha=0 核值与 v23 公式逐位一致 |
| 6 | 禁止项 | 未启动 Stage2/3/4 |

## 目标(冻结 graphcoord 构建)

- sha `3aab7c28baa9528e043a83838fdc5094145d5c8f116e5beaabca899740c8340c`
- digest `b92e47a6d5dbca6115dbd1deccd2980d4ec0e36670b1ab67a184c4f1c8f7569c`
- valid `7,852`,motif edges `146,894`
- 核统计与 v23 identity 逐位相同:`0.697489/0.990926/1.165267/0.981180`,范围 `1.670659×`

## 验证

| 项 | 结果 |
|---|---|
| 机制+变异+守卫+centering | **74 passed** |
| 零曲率(含 `content_digest`) | `np.array_equal` 全键通过 |
| alpha=0 / alpha>0 centering | 不居中 / 居中,均有断言 |
| CPU gloo DDP | `DDP_OK world=4` |
| 单卡 CUDA | `CUDA_OK`(A100-40GB) |

## 边界

`curvdiff_m3.py`/`zero_diag.py` 为 m3 谱系通用的曲率距离/扩散目标数学(与 graphcoord、model、
训练框架无关);v33 未保留任何 v23 框架文件(`v23_framework_files_retained=[]`)。
