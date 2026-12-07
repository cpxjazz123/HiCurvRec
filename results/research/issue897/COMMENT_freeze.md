## 验收清单冻结（#897，第一段：机制实施）

- Issue body sha256: `71011b84aed5377a0cb737626aafbeeafa363d7ab59eeef0ba88eac0814da4ca`（3261 bytes）。
- `INFRA_MODE = FROZEN`；**严禁训练**：不启动 Stage2、SID 导出/准入、Stage3、Stage4。
- 复制起点：`stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq` → 目标树
  `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v27_rq`；`model/*.py` 必须逐字节一致。
- 机制修改范围：目标树机制模块 + trainer 接线 + 机制测试；不改 `model/`、不改 `tools/`。

清单 `C1..C6`：C1 复制清单/逐文件 SHA/机制 diff/冻结输入 + model 零 diff；C2 v27 公式、纯流形 `c`、零曲率严格退化与正定有界；
C3 全部机制单测（零曲率与欧氏逐位相等、全正/混合符号、去自环+对称、同度拓扑、curvdiff gradcheck 非零、零权重等价）；
C4 真实 `world_size=4` DDP smoke；C5 无训练/无 beh/无共现坐标；C6 提交推送并关闭。

公式与数据契约见 `results/research/issue897/CONTRACT.md` §3–§4：`c` 仅来自冻结校准（issue572），
`K = exp(clip(gain·amp, -50, 50))`，中位数中性，`Σ|c|=0` 或 `gain=0` 时 `K≡1`。
