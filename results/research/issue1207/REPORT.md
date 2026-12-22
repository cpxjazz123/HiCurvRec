# Issue #1207: 真正直接均匀模体融合（G_direct_uniform）

## 1. 研究目的与结论摘要

- 定义：对 canonical P4/K1,3/C4 两跳扩散截断 SVD 32 维坐标先逐视图 L2 归一化，对可用视图做掩码等权平均，再最终 L2 归一化；无任何可学习投影、注意力网络、结构坐标训练、排序监督、关系损失或 optimizer.step。
- Target：`rq2_G_direct_uniform/target.npz` sha256 `927c1528b507c96e3c6250894303f1832c1afc1c0be13f7bdad72cee01f0b7d6`，digest `44f4cd8e1b3324a4e2dc2c77eafd906082c4ed405f51ce96fa91ab15921031bf`；两次独立 Stage2 MCP worker 逐位一致。
- 最终 Stage4 T5（原生动态词表 793/792）：R@5 `0.0801`，R@10 `0.1002`，NDCG@5 `0.0680`，NDCG@10 `0.0745`，full hits `2483`。
- 主要结论：直接无训练融合 R@10 低于可学习投影均匀融合 (-0.0888 pp) 与 G9 (-0.0081 pp)，但高于完整共购图 (+0.3593 pp) 与原始自适应融合 (+0.3875 pp)；直接平均并未整体失效，但仍未达到可学习投影均匀融合；学习投影与连续监督对 SID/T5 有实际作用。
- 局限：独立 SVD 坐标之间没有天然统一坐标基，直接相加可能受符号/基方向影响；本实验按 issue 要求未额外对齐，因此差异不能单独解释为投影尺度或监督的因果效应。

## 2. 冻结定义与实现验证

- 公式：`u_i^(m)=x_i^(m)/max(||x_i^(m)||_2,1e-12)`；`a_i=sum_{m in M_i} u_i^(m)/|M_i|`；`z_i=a_i/max(||a_i||_2,1e-12)`。
- 无有效模体：输出零向量、valid=false；无有效模体计数 `37`。
- 有效行 `9885`；可用视图模式 `{"P4": 2, "P4+K1,3": 467, "P4+K1,3+C4": 9416, "none": 37}`。
- 诊断：learnable_parameter_count=`0`，training_steps=`0`，optimizer_steps=`0`，relation_supervision_used=`False`；cancel_valid=`0`，zero_norm_input_rows=`0`。
- 训练入口证据：`stage3_start` 4 卡 1000 epochs seed 42；Stage4 150 epochs beam 20 确定性；Stage3/Stage4 均通过既有 MCP。
- TDD 测试：`tools/stage5_runtime/tests/test_stage5_direct_uniform.py` 3 passed；完整 Stage5 suite 48 passed；候选树 `18 passed`。
- 候选树相对锁定连续监督树只改了 `ARM_NAME`、target 路径/hash/digest 与对应测试断言；`config/train_config.json` 及其他源码逐文件一致。
- Relation labels 仅在事后诊断（Stage5/结构评估）使用，不参与 target 计算；target builder 单测以 monkeypatch 证明未调用关系相似度 loader 或训练事件 loader。

## 3. 正式对照表（各 SID 原生动态词表）

| 结构监督方式 | 结构表示学习方式 | vocab/EOS | R@5 | R@10 | NDCG@5 | NDCG@10 | full hits |
|---|---|---:|---:|---:|---:|---:|---:|
| 完整共购图 | 连续监督 | 790/789 | 0.0771 | 0.0966 | 0.0642 | 0.0705 | 2394 |
| 直接均匀融合（新增） | 无投影、无结构坐标训练 | 793/792 | 0.0801 | 0.1002 | 0.0680 | 0.0745 | 2483 |
| 可学习投影的均匀融合 | 连续监督、固定等权 | 791/790 | 0.0815 | 0.1011 | 0.0682 | 0.0746 | 2505 |
| 原始自适应融合 | 连续监督、逐商品权重 | 784/783 | 0.0774 | 0.0964 | 0.0660 | 0.0721 | 2387 |
| 全局均匀权重约束自适应融合（G9，探索性参考） | 继承均匀投影、全局/局部监督及 KL | 789/788 | 0.0812 | 0.1003 | 0.0678 | 0.0740 | 2485 |

### 相对对照组的指标差（pp）

| 对比 | ΔR@5 | ΔR@10 | ΔNDCG@5 | ΔNDCG@10 |
|---|---:|---:|---:|---:|
| G_direct_uniform_minus_G | +0.2705 | +0.3875 | +0.2027 | +0.2380 |
| G_direct_uniform_minus_G9 | -0.1050 | -0.0081 | +0.0186 | +0.0465 |
| G_direct_uniform_minus_G_full | +0.3068 | +0.3593 | +0.3777 | +0.3960 |
| G_direct_uniform_minus_G_uniform | -0.1332 | -0.0888 | -0.0158 | -0.0101 |

逐样本 Top-10 命中与 test 级 McNemar/bootstrap：Stage4 MCP 按仓库政策启用 `GENREC_COUNT_ONLY=1`，未生成 candidate predictions/trace，因此 candidate 逐样本 test 向量 NOT_AVAILABLE；对照组 per-sample NPZ 存在于 `results/research/rq2_continuous_fusion/per_sample/`。Stage5 验证集逐事件配对检验见第 5 节。

## 4. 结构与 SID 诊断

| 组 | target effrank | train Pearson/Spearman/top10 | valid Pearson/Spearman/top10 | valid same-anchor joint | L1/L2/L3 distinct | L1/L2/L3 collision | L1 hard ER | conditional G3 bits |
|---|---:|---|---|---|---|---|---:|---:|
| G_direct_uniform | 16.481 | 0.292/0.319/0.049 | 0.285/0.309/0.043 | 0.320 | 3/314/8001 | 0.9997/0.9684/0.1936 | 0.0173 | 5.2013 |
| G_uniform | 27.315 | 0.439/0.403/0.065 | 0.413/0.387/0.057 | 0.361 | 52/4072/9444 | 0.9948/0.5896/0.0482 | 0.7970 | 1.7584 |
| G_full | 19.739 | 0.326/0.307/0.049 | 0.324/0.306/0.047 | 0.364 | 45/3750/9377 | 0.9955/0.6221/0.0549 | 0.7845 | 1.9099 |

### 各层码本占用与最大桶

| 组 | occupancy L1/L2/L3 | max bucket L1/L2/L3 | SID sha256 |
|---|---|---|---|
| G_direct_uniform | 3/249/256 | 9602/165/22 | f197e423917f35086fedd812bab6477c5af3aa29768147a6e5daab0cf8f3793e |
| G_uniform | 52/256/256 | 638/45/20 | 7a67459e16696e500bc3df5911ffaaf65889e48d555199b07095a4cb772d6fb0 |
| G_full | 45/256/256 | 672/47/19 | 0ffca231021d867823a2b6f40e2febbdefb7a27ca80bb5ab409681e9249e131a |

### 粗/细粒度关系前缀共享率（valid hierarchy overall）

| 组 | fine/coarse/inter same_l1 | fine/coarse/inter same_l3 |
|---|---|---|
| G_direct_uniform | 0.990/0.982/0.949 | 0.001/0.000/0.000 |
| G_uniform | 0.182/0.113/0.034 | 0.002/0.000/0.000 |
| G_full | 0.172/0.117/0.034 | 0.002/0.000/0.000 |

G_direct_uniform Stage3 码本占用与碰撞：occupancy `[3, 249, 256]`，max bucket `[9602, 165, 22]`；L3 collision `0.1936`（碰撞硬门槛 <0.4 通过，但明显高于 G_uniform）。

## 5. Stage5 配对验证、SID 分层与 target geometry

| baseline | top1 Δpp (p) | top5 Δpp (p) | top10 Δpp (p) | target overlap@10 | valid mask agreement |
|---|---|---|---|---:|---:|
| G_uniform | -0.0323 (0.519) | -0.1455 (0.0481) | -0.5822 (2.18e-10) | 0.3239 | 1.0000 |
| G_full | -1.4757 (4.84e-67) | -3.3395 (8.25e-121) | -4.3907 (3.52e-157) | 0.0277 | 1.0000 |

| baseline | SID L1 distinct/collision | L2 distinct/collision | L3 distinct/collision |
|---|---|---|---|
| G_uniform | 3/0.9997 | 314/0.9684 | 8001/0.1936 |
| G_full | 3/0.9997 | 314/0.9684 | 8001/0.1936 |

## 6. 验收清单与证据

- [x] C1 `G_direct_uniform` spec 注册于 Stage2 MCP target service/worker，并生成独立 target manifest。
- [x] C2 单测覆盖无 trainable 参数/无 optimizer 步骤、参考公式、三/二/单/零视图、零向量/抵消边界、item order/dtype/32d/hash；未读取关系监督/训练标签路径。
- [x] C3 `mcp__stage2_generate_target --spec G_direct_uniform --verify-repeat` 两次独立 worker 逐位一致，`verified=true`。
- [x] C4 候选树仅 ARM_NAME/target binding 变化，树测试 18 passed；Stage3 run 完成、Section-63 metrics 已记录。
- [x] C5 Stage4 150 epoch 动态词表完整 test_final。
- [x] C6 Stage5 collect 对 G_uniform 与 G_full 完成并记录配对检验；per-sample candidate 缺失原因如实记录。
- [x] C7 报告、测试收据、代码与结果提交推送，Issue 评论并关闭。

证据路径：`results/research/issue1207/`、`results/research/motifgraphsid/stage5_targets/rq2_G_direct_uniform/{manifest,stats}.json`、`results/stage2_RQ-VAE/TIGER_2018_motifgraphsid_G_direct_uniform_rq/stage2_metrics/`、`results/stage3_T5Train/TIGER_2018_motifgraphsid_G_direct_uniform_rq/`。

Stage3 run_id `stage2_acc9e32d74dd47b183b75807c2ce5a10`，SID sha256 `f197e423917f35086fedd812bab6477c5af3aa29768147a6e5daab0cf8f3793e`；Stage4 checkpoint sha256 `0be25c1ae26fef3eaa888c976e3ddd03405edb48d3d5af960c16dad33764b890`；test_final `results/stage3_T5Train/TIGER_2018_motifgraphsid_G_direct_uniform_rq/logs/Amazon_2018_Instruments/Dec-22-2026_12-22-58/test_final.json` (`4d0e9dbcd335c4e26e1ff23e9ba7a0db1b9cd74c4a893baa0db731dae7b68c22`)。

