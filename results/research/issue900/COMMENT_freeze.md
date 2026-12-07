## 验收清单冻结（#900 第一段：机制实施）

- Issue body sha256: `a0a77088d2023f9d411adcbc3bf980727a99e72fa7527ebd60c9e54dafe988c7`（3447 bytes）。
- `INFRA_MODE = FROZEN`；**严禁训练**：不启动 Stage2/SID/Stage3/Stage4。
- 复制起点：`stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq` → `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v28_rq`；
  `model/*.py` 必须逐字节一致；严禁从 v27/归档/已关闭候选复制。
- 机制修改范围：目标树机制模块 + trainer 接线 + 机制测试；不改 `model/`、不改 `tools/`。

清单 `C1..C6`：C1 复制清单/逐文件 SHA/机制 diff/冻结输入 + model 零 diff；C2 v28 公式（非负曲率模长加权、高动态范围 caps）、
纯流形 `c`、零曲率严格退化与正定有界；C3 全部机制单测（零曲率逐位相等、全正/混合符号、去自环+对称、同度拓扑、
curvdiff gradcheck 非零、零权重等价）；C4 真实 4 卡 DDP smoke；C5 无训练/无 beh/无共现；C6 提交推送并关闭。
