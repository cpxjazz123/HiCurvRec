## #902 第一段完成（K_geo v29 graphwedge 机制实施，禁训）：13/49 tests passed，4 卡 DDP OK

**未启动任何 Stage2/SID/Stage3/Stage4 训练；`model/*.py` 与复制起点逐字节一致。**

- **复制与登记**：从唯一允许起点 `graphcoord/TIGER_2018_graphwedge_rq` 复制 16 文件（15 个逐字节一致，
  仅 `train_rqvae.py` 接线修改），新增 6 个机制/文档/脚本/测试文件；基线 repo SHA `af1baca7…`、
  源树最后提交 `1165c4ed…`；冻结输入 SHA 已登记；逐文件 SHA 见 `COPY_MANIFEST.json`，
  机制 diff 见 `MECHANISM_DIFF.diff`。
- **机制**：`tau=0.1`，`phi_r = 0.5·log((1+tau)/(r+tau))` 替代 v28 的 `1−r` 硬顶（`r=1` 精确为 0，
  近邻高分辨、远距对数温和衰减）；`s_abs/s_global/s_local` 全部使用对数比值；`w_loc=|c|/Σ|c|` 非负；
  `cap_pos=2.0+0.5·tanh(aniso)`；`c` 仅来自 issue572 冻结校准（sha `28750276…`，gain `0.40509366…`）；
  `Σ|c|=0` 或 `gain=0` 时 `K≡1` 且与欧氏 `build_arrays` 逐位相等；无模体分支/查表/固定曲率/`K_- * K_+`。
- **测试**：机制 **13 passed**；目标树全量 **49 passed / 0 failed / 0 skipped**；
  覆盖 `phi_r(1)=0` 与对数斜率、零曲率、全正/混合符号、去自环+`(A−Aᵀ).nnz==0`、同度拓扑、
  curvdiff gradcheck、零权重、公式逐项复算。
- **DDP**：真实 `world_size=4` gloo smoke → `DDP_OK world=4 loss=1.63077152 coord=0.00829349`（exit 0）。
- **边界**：未生成全量 v29 coords/identity；`scripts/build_target_v29.py` 留待第二段白盒审查通过后执行。

证据：`results/research/issue902/` 与目标树 `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v29_rq/`。
