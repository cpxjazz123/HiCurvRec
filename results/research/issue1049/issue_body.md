## 背景：target/loss/SID 初始化全部负例，换到推理期重排

- v23 逐边核 recip 1,802（−334）；U1b 节点势 1,745（−391）；U2 CALK 逐 item 损失 2,062（−74）；U3b 块 target 温度 1,963（−173）；U4 CACI 码本初始化 1,921（−215）。
- 五种机制都在改 **target / loss / codebook**；recip 的 L1 几何对训练侧扰动极敏感，最好也只是 −74。
- 本 Issue 换 locus：**不改 target/SID/模型/训练**，只在 Stage3 推理期对模型已有的 Top-K 候选做曲率感知重排。

本 Issue 是**第一段机制实施（禁训）**：实现 **CATR（Curvature-Aware Top-K Re-ranking）** 与只读 headroom 诊断；**严禁 Stage2/SID/Stage3/Stage4**。

## 新机制假设

模型 top-20 中可能存在真实 item 落在 11–20；如果它们的流形曲率与 query 更接近，可以用一个曲率相似度核把它们推进 top-10。该机制完全不改模型/SID/target/训练，只重排已有候选；零曲率时排序逐位不变。

### 与历史 re-ranking Issue 的区别

`#274`/`#287`/`#269` 是 **Stage2 训练期的正/负 pair 选择与 ranking loss**；CATR 是 **Stage3 推理期的 top-K 重排**，不改训练、不改 target、不改 SID、不改 model。两者不是同一机制。

## 数学定义

输入：
- 每个 item 的流形 calibration `raw ∈ R^{N×32}`（纯流形坐标）；
- `c ∈ R^4`，`κ = ||c||/(||c||+C0)`；
- Stage3 推理 trace 中每个 query 的 Top-K 候选及模型分数（K=20 或 trace 的 beam；不重跑模型）。

定义：
1. query q 与候选 i 的流形相似度
   `s(q,i) = <raw_q, raw_i> / (||raw_q|| ||raw_i|| + EPS)`；
2. 曲率核 `K(q,i) = exp(κ · γ · s(q,i)) > 0`，有界；
3. 重排分数
   `z_model` = 对每个 query 的候选模型分数做 z-score；
   `score' = z_model + LAMBDA · κ · s(q,i)`；
4. 按 `score'` 降序取前 10；`c=0` 或 `LAMBDA=0` 时直接返回原排序（逐位不变）。

固定常数（5 模体共享，预注册，不得按模体调整）：

- `C0 = 1.0`
- `γ = 1.0`
- `LAMBDA = 0.5`
- `K = 20`（若 trace 的 candidate 数少于 20，用实际长度）
- `EPS = 1e-12`

硬约束：

- **零曲率严格退化**：`Σ|c_j|=0` 或 `LAMBDA=0` 时返回原 top-10，rank/顺序逐位相等。
- **纯流形曲率驱动**：只用 calibration `raw/c`；不得用图曲率、SID、行为频率。
- **正定有界**：`K>0` 有界；`score'` finite。
- **无模体分支/无查表/无双核/#604**：`catr.py` 不出现模体名或 v23/U1/U2/U3/U4 常数。
- **model/*.py 零改动**；target/SID/训练逻辑不变；不做 replay。

## 实施范围

对 `m ∈ {m3, ffl, wedge, m4, recip}` 各建一个候选：

`stage2_RQ-VAE/TIGER_2018_graph<m>_geokernel_u5_catr_rq/`

复制起点（逐文件，禁止从已关闭候选复制）：

`stage2_RQ-VAE/graphcoord/TIGER_2018_graph<m>_rq/`

新增：

- `catr.py`：共享核心（相似度、核、z-score 重排、零曲率短路）。5 份 SHA-256 必须一致。
- `rerank.py`：读取 Stage3 trace/predictions，输出重排后的 top-10 与 `test_final_reranked.json`；不重跑模型。
- tests：
  - `test_catr_zero_curvature.py`：c=0 → top-10 与原排序逐位相等；
  - `test_catr_zero_lambda.py`：LAMBDA=0 → 同上；
  - `test_catr_kernel_bounded.py`：全正/全负/混合 c，K>0 有界、score finite；
  - `test_catr_rerank_synthetic.py`：构造已知 top-20，确认可将 11–20 的合适候选推入 top-10；
  - `test_catr_no_model_change.py`：`model/*.py` 20/20 零 diff；target/SID 路径不变；
  - `test_catr_shared.py`：5 份 `catr.py` SHA-256 一致、常数一致、无 motif 名/无旧机制常数；
  - `test_catr_determinism.py`：同一 trace 两次重排结果逐位一致。
- `scripts/catr_headroom.py`：只读扫描 Phase 1 归档 trace，输出每模体：
  - top-10 hits、top-20 recall、真实 item 落在 11–20 的数量；
  - 若 `top20_recall - top10_hits` 不足以提供 headroom（例如 <5），标记该模体“无重排空间”，第二段不应启动。

## Headroom 诊断（只读，不训练）

对 5 个模体的 Phase 1 归档 trace（`decode_trace_table.csv` / `test_final.json`）计算：
- top-10 命中；
- top-20 命中（若 trace 提供候选列表）；
- rank 11–20 中的真实 item 数；
- 曲率相似度与命中/未命中的相关性（只读统计，不做模型改动）。

若某模体 top-20 与 top-10 没有差异，CATR 无法提升 hits@10；第二段只应在有 headroom 的模体上评估。

## 验收

1. 5 个候选树存在，复制自对应 `graphcoord/<m>_rq`；`model/*.py` 20/20 零 diff；
2. `catr.py` 5 份 SHA-256 一致；常数一致；无 motif 分支/无旧机制代码/无图曲率；
3. c=0 / LAMBDA=0：原 top-10 逐位不变；
4. 全正/混合 c：K>0 有界、score finite；合成重排测试 PASS；
5. 同一 trace 两次重排逐位一致；
6. target/SID/训练路径不变；无 Stage2/SID/Stage3/Stage4/正式 run；
7. `catr_headroom.json` 覆盖 5 模体，给出 top-10/top-20/headroom；
8. 证据写入 `results/research/issue<本 Issue 编号>/`，关闭等待白盒审查。

## 明确禁止

- 本 Issue 内不得启动 Stage2、SID 导出/准入、Stage3、Stage4 或正式 run；
- 不得改 target、SID、图、loss、`model/*.py`、`tools/`、`stage3_T5Train/`、`assets/`；
- 不得复制 v23/U1/U2/U3/U4 的核代码或常数；
- 不得按模体调整 `C0/γ/LAMBDA/K` 或增加 motif-specific 常数；
- 不得使用图曲率、行为频率、`beh` 监督、普通全图共现扩散坐标；
- 不得把 CATR 扩大为训练期 pair ranking；本 Issue 只实现推理期 top-K 重排。

## 备注

- 本 Issue 是 U5 的第一段实施，不是训练授权；第二段需在白盒零缺陷 + headroom 诊断通过后另行签发。
- 第二段优先使用 Phase 1 归档 trace 做只读重排评估；若 trace 不足，才授权一次单卡 Stage2/3 baseline 运行。仍按 recip → m4 → wedge → ffl → m3 顺序，负例即停；5/5 全部 ≥ S_single 才算通用成功。
- U1/U1b/U2/U3/U4 已证伪并冻结；CATR 是**新 locus**（推理期重排），不是它们的调参或变体。

