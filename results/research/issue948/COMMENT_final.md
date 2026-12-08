## #948 实施修复完成 — graphm3 v33 恢复冻结 graphcoord,仅保留 alpha-gated centering

**修复:**
- `graphcoord.py` 从 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq` 逐字节恢复
  (sha `f29fb0be…`,`graphcoord_zero_diff=true`),v23 版本已移除;
- 只保留 v23 的核形状:**alpha-gated centering** `z_bal = z − alpha·q50(z)`(m3 `alpha=0` → 不居中);
  权重 `2.0/0.5/0.2`、amplitude、caps/gain 与 v28/v32 公式一致;
- `model/*.py` 4/4 逐字节一致;`train_rqvae.py` 仅身份/接线;未从 v23 保留任何框架文件
  (`v23_framework_files_retained=[]`)。

**零曲率严格等价:** `g=0`/零曲率 → `K≡1`,与冻结 `graphm3.build_arrays` **逐位相等**,
覆盖 `raw/coords/mu/sd/valid/item_ids/content_digest`(测试 `np.array_equal` 全键通过)。

**目标差异(如实记录):** v33 目标 sha `3aab7c28…`、digest `b92e47a6…`、valid `7,852`、
edges `146,894`;核统计与 v23 identity 逐位相同(`0.697489/0.990926/1.165267/0.981180`,
范围 `1.670659×`)。目标 vs v23 的 Procrustes 为 **`0.353003`**,来自冻结 graphcoord 的
退化子空间旋转,属允许的 lineage 差异,**不再通过替换 graphcoord 消除**。

**验证:** 74 passed(含 alpha=0 不居中、alpha>0 居中、alpha=0 核值与 v23 公式逐位一致、
零曲率含 digest);CPU gloo `DDP_OK world=4`;单卡 CUDA `CUDA_OK`(A100)。
未启动 Stage2/SID/Stage3/Stage4。

证据:`results/research/issue948/`(BUILD_TARGET_FROZEN、COPY_MANIFEST、TREE_SHA256SUMS、
PYTEST_FULL、DDP_GLOO、CUDA_SMOKE、REPORT、VERDICT、DEFECTS)。
