# RQ3 继续迭代报告（迭代 2）：解耦方向/半径与 RMS 归一化半径

一张表紧跟一段分析；所有实验均为 Amazon-2018 Instruments、seed=42。

## 迭代 1 的遗留问题与本次改动

上一轮 D（单位范数取消）出现范数贴上限（83.0% 商品 >95% 上限）与有效秩坍塌（1.59）。本次将方向与半径显式解耦：方向来自单位归一化 ViewFusion；半径由共享线性头给出，并实现两种参数化：`bounded`（sigmoid 压入 [0.25,2.0]）和 `rms_normalized`（tanh 指数缩放后按全部有效商品 RMS 固定为 1，避免整体尺度成为 logit 温度旋钮）。欧氏与双曲共享完全相同的方向/半径架构与参数量，仅评分距离不同；双曲温度在训练批初始 non-self logit std 上与同配置欧氏解耦模型对齐。

## P1/P2：解耦方向-半径的欧氏/双曲对照

| 组 | 空间/半径模式 | 温度 τ | 验证集 Top-10 ↑ | 有效秩 | 半径 mean±std | 5% 边界占比 | 半径-支持度 Spearman |
|---|---|---:|---:|---:|---:|---:|---:|
| R_E (欧氏 / bounded) | euclidean | 1.0000 | 0.07800 | 9.80 | 1.994±0.026 | 0.994 | 0.369 |
| R_H (双曲 / bounded) | hyperbolic | 1.1303 | 0.06748 | 13.00 | 1.993±0.010 | 0.998 | 0.425 |
| R_E_rms (欧氏 / RMS 归一化) | euclidean | 1.0000 | 0.06983 | 3.94 | 0.983±0.184 | 0.000 | 0.601 |
| R_H_rms (双曲 / RMS 归一化) | hyperbolic | 1.0990 | 0.06744 | 4.35 | 0.986±0.169 | 0.000 | 0.469 |

**分析：** bounded 两组半径仍高度饱和（R_E 99.4%、R_H 99.8% 落于上限 5% 邻域），说明仅设范围上限仍会被模型当作全局 logit 缩放旋钮；RMS 归一化成功消除了饱和（边界占比 0%，半径 std 约 0.17–0.18，学习到的半径与训练支持度相关 Spearman 0.60/0.47），但验证排序显著低于原 A（0.0988），R_E_rms=0.0698、R_H_rms=0.0674，且同配置欧氏高于双曲。结论：**显式解耦半径确实让表示使用了径向自由度，但当前排序监督下的径向自由度没有转化为验证排序收益，负曲率也没有优于匹配的欧氏径向对照。**

## P2：多粒度几何与切空间保持

| 组 | L5 fine/coarse/inter (norm) | 联合顺序概率 | 粗/细近邻纯度 | 空间-切空间 Spearman | top-10 重合 |
|---|---|---:|---:|---:|---:|
| R_E | 0.560 / 0.692 / 1.004 | 0.443 | 0.089 / 0.056 | 1.0000 | 1.000 |
| R_H | 0.813 / 0.881 / 1.002 | 0.402 | 0.090 / 0.057 | 0.9999 | 0.996 |
| R_E_rms | 0.470 / 0.592 / 1.005 | 0.410 | 0.068 / 0.040 | 1.0000 | 1.000 |
| R_H_rms | 0.493 / 0.620 / 1.004 | 0.385 | 0.074 / 0.045 | 0.9972 | 0.925 |

**分析：** 四组在全部粒度都满足 `d_fine<d_coarse<d_inter`；RMS 归一化双曲的切空间保持接近但非完全（Spearman 0.997、top-10 重合 0.925），近邻纯度低于 bounded 组（0.074/0.045 vs 0.090/0.057），说明固定整体半径缩放后仍有轻微的径向-角度耦合损失。多粒度排序方向成立不等于邻域保真提升。

## P3/P4：SID 量化保留与正式 Stage3 推荐性能

| 监督方式 | L1 distinct | L2 prefixes | L3 triples | L3 collision | max bucket(L1) | L1 hard ER | readout L5 排序 | 目标-读出 Spearman / top10 重合 | R@5 | R@10 | NDCG@5 | NDCG@10 |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 欧氏 A (v3 task-fusion) | 46 | 4276 | 9482 | 0.0443 | 626 | 0.8080 | True | 0.512 / 0.091 | 0.0836 | 0.1041 | 0.0694 | 0.0760 |
| 双曲 R_H_rms | 46 | 3611 | 9396 | 0.0530 | 761 | 0.7387 | True | 0.954 / 0.135 | 0.0744 | 0.0926 | 0.0619 | 0.0677 |

**分析：** RMS 双曲 SID 通过 Stage3 碰撞门禁（L3 collision 0.0530 < 0.4），L1 distinct=46 与欧氏相同，但 L2/L3 独占码更少，L1 hard ER 更低（0.7387 vs 0.8080；即 L1 正命中率更高，但这是共享码增多/负命中概率也需并列看）。量化后读出几何两层都满足 level5 排序；双曲目标-读出 Spearman/近邻重合高于欧氏。但最终正式 Stage3 配对结果：hyper R@10=0.0926 vs euclid 0.1041，delta=-1.1505pp，McNemar exact p=2.72308e-20，paired bootstrap 95% CI [-1.4048, -0.9164]pp；R@5/NDCG@5/NDCG@10 同步下降。逐样本诊断与正式 `test_final` 指标及 Top-10 命中数完全一致。

- Stage2 正式运行：`stage2_52bfe52ecff5430b818fb512d055c2fd`（4 卡、1000 epochs、seed=42、exit 0）；SID sha256 `9caf95a7c5dc2a1cc320616bc163d049d78424b3dd6830d5e30a592e5336e7b0`。
- Stage3 checkpoint sha256：`17145f32746288981c072b2911feff0dd3203528e5a78ad1b21f95c819280a36`；layer_hits full=2294 vs 欧氏 2579。
- Top-10 命中补偿：双曲-only=338，欧氏-only=623，both=1956，neither=21855。
- 按商品行为支持度/流行度的分层结果与成对 p 值见 `p4_stage3_results.json` 的 `strata`。
- P4 跨数据集验证：Beauty/Sports 资产不在当前仓库，未执行。

## 产物

- `results/research/rq3_revision2/p2_geometry_results.json`
- `results/research/rq3_revision2/p3_quantization_results.json`
- `results/research/rq3_revision2/p4_stage3_results.json`
- `results/research/rq3_revision2/REPORT_RQ3_ITERATION2.md`
- `tools/research/rq3_revision2_radial.py`, `rq3_revision2_run.py`, `rq3_revision2_p2.py`, `rq3_revision2_p3_quantization.py`, `rq3_revision2_p4.py`
