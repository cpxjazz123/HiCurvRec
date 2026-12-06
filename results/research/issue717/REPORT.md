# Issue #717 - R3-VAE 恢复式 (5) 的 Top-K 原权重残差更新

## 结论

`ALIGNED`。旧 `R3RQLayer.forward` 用 `weights @ codebook`，把全部 M 个码字都放入式 (5) 的混合；论文只取权重最大的 K 个，并用这些项的**原 softmax 权重**混合。修复新增 `r3.mix_topk`（K=4 仓库基线，`K > M` 时覆盖全部码字），真实 `RQVAE.forward` 与 `get_indices` 共用该路径。全码本分母、SID 的 `argmax`、逐层减残差均未改。

## 反例与修复

五个码字 `(1,0),(1,1),(1,-1),(0,1),(-1,1)`，残差 `(1,0)`，K=4。第五个码字权重最低但非零：

| 项 | 旧 | 新 |
|---|---|---|
| 首层混合 | 全部 5 个码字 | **仅前 4 个原权重** |
| 与独立参考差 | `w5·c5`，max **0.059639** | **0** |
| 首层硬索引 | 0 | 0（不变） |

独立参考只使用论文式 (3)–(5) 的投影、归一化点积、全分母 softmax 与 `topk` 原权重和，不调用候选量化器。

## 验收

- 三层真实 R3 量化路径：累计向量与独立递推误差 **0**，三层硬 SID 逐位相等；`get_indices` 同样一致。
- 固定上游梯度：`ref` 与码本梯度 vs 独立参考误差 **0**；落选第 5 行仍通过 softmax 分母获得梯度（范数 0.006796）。
- `K=M`（3 码）退化为全混合，误差 **0**；真正并列保留首索引 0。
- 保存/重载后硬 SID 精确相等；R3 全量 **10/10**。
- 隔离 diff 仅 `r3.py`、`model/layers.py` 与新增 `tests/test_r3_topk.py`；K-Means 初始化与 SC/PD 独立路径未改。
- **未启动完整 Stage2 或完整 Stage3**。

候选修复提交 `407ede4782ac`，源码 digest `77c81f67670825f8ab850eaf0ddd0148c5d540885791f7bafbeb7c2645b74d79`。证据 `results/research/issue354/mechanism_evidence/TIGER_2018_r3_rq/alignment/407ede4782ac__noconfig__issue717.json`；审计 `audit_ten.py` 为 ALIGNED (10/10)。
