## #897 第一段完成（K_geo v27 graphwedge 机制实施，禁训）：12/48 tests passed，4 卡 DDP OK

**未启动任何 Stage2/SID/Stage3/Stage4 训练；`model/*.py` 与复制起点逐字节一致。**

- **复制与登记**：从唯一允许起点 `graphcoord/TIGER_2018_graphwedge_rq` 复制 16 文件（15 个逐字节一致，
  仅 `train_rqvae.py` 接线修改），新增 6 个机制/文档/脚本/测试文件；基线 repo SHA `46339eb2…`、
  源树最后提交 `1165c4ed…`；冻结输入（graph/train/items/metadata/issue572 calibration）SHA 已登记；
  逐文件 SHA 见 `COPY_MANIFEST.json`，机制 diff 见 `MECHANISM_DIFF.diff`。
- **机制**：纯流形 v27 统一核（`nm/aniso/blend` + `s_abs/s_global/s_local` + 中位数中性非对称饱和，
  `K=exp(clip(gain·amp,−50,50))`）；`c` 仅来自 issue572 冻结校准（sha `28750276…`，gain `0.40509366…`）；
  `Σ|c|=0` 或 `gain=0` 时 `K≡1` 且与欧氏 `build_arrays` 逐位相等；无模体分支/查表/固定曲率/`K_- * K_+`。
- **测试**：机制 **12 passed**；目标树全量 **48 passed / 0 failed / 0 skipped**；
  覆盖零曲率、全正/混合符号、去自环+`(A−Aᵀ).nnz==0`、同度拓扑、curvdiff gradcheck、零权重、公式逐项复算。
- **DDP**：真实 `world_size=4` gloo smoke → `DDP_OK world=4 loss=1.63077152 coord=0.00829349`（exit 0）。
- **边界**：未生成全量 v27 coords/identity；`scripts/build_target_v27.py` 留待第二段白盒审查通过后执行。

证据：`results/research/issue897/` 与目标树 `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v27_rq/`。
