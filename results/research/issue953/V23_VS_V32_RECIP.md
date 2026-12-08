# v23 vs v32-shell on graphrecip — 白盒对齐(#953)

## 结论

在 recip 标定下 **v23 与 v32 shell 的核形状几乎相同**:

- anisotropy `0.515873 > 0.265` → `w=1`,两者都走 v9 分支:
  权重 `abs=0, norm=0.5, local=1.0`,amplitude `tanh(z)`;
- v23 额外的 alpha-gated centering 在该标定下 `alpha = 7.649e-08`,居中项量级 ~1e-8,
  数值上可忽略;
- v23 另有一处 signed/unsigned local 权重混合 `w=(1-alpha)·c/Σ|c|+alpha·|c|/Σ|c|`,
  在 alpha~1e-8 时与 v32 的 signed 权重差异 ~1e-8。

因此 "v23 有而 v32 没有" 的实质项在 recip 上只有这两个 alpha 量级的细节;v35 保留它们后
**核统计与 v23 identity 逐位相同**。

## 标定输入(相同)

`results/research/issue729/motif_recip_mixed_coords.npz`;curvatures
`-0.994333/-0.994150/0.497443/0.185471`;gain `0.46827845433839166`;
sigmas `3.177486/1.735866/0.428520/0.494014`;valid `2,052`;motif edges `7,156`。

| 项 | v23 | v35(复现) |
|---|---|---|
| abs/norm/local 权重 | `0 / 0.5 / 1.0` | `0 / 0.5 / 1.0` |
| alpha / w / gate | `7.649e-08 / 1 / 0` | 同 |
| amplitude | `tanh(z)` | `tanh(z)` |
| K min/q50/max/mean | `0.6260791744829406 / 0.9770542301170859 / 1.5967196492790272 / 1.070624342168408` | **逐位相同** |
| 范围 / enhanced | `2.550348× / 47.79%` | 同 |

## 目标差异(如实记录)

- v35 目标 sha `213d8d59…`,digest `80620d7d…`,valid `2,052`,edges `7,156`(与 v23 相同);
- **Procrustes(v35, v23) = `0.932412`**,远大于 0.05;
- 原因:`graphcoord.py` 代际。v23 源码快照 `4fc2cfa9…` 含退化子空间规范化
  (`DEGENERATE_RTOL`,k=64 截断),冻结基线 `1bed2b3f…` 用 k=32 符号规则;recip 的有效子图只有
  2,052 节点且谱近退化,截断/旋转差异被放大到 0.932;
- 按 #953 "`graphcoord.py` 保持冻结基线、不得从 v23 复制" 的要求,**不为消除该残差改 graphcoord**;
  核形状已逐位复现,目标差异属允许的 lineage 差异,第二段判定使用 `S_single=2,122`。
