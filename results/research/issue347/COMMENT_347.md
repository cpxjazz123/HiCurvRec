# #347 结论：双图 GGNN 量化前融合（单候选，2018）

## 机制实现与激活
- 双图编码位于量化器之前：`model/dugraph.py`（融合器为 `RQVAE.fusion`，`fuse()` 对原始 T5 表做两路 2 层 GGNN，超节点仅参与消息传播、不生成 SID）。checkpoint 自证导出一致（`export_manifest.json`：`same_l3 = 1.0`）。
- 手算小图验证：超节点连接、消息传递方向、形状、两路梯度、CUDA 表迁移、复算一致性，8 个确定性用例全过。
- 只读干预（同一 checkpoint 关闭超节点）：1,797 个三角成员中，3.4% 改变 L1、10.5% 改变 L1-L2、15.6% 改变前三码；编码器输出的扰动为成员 0.0411，非成员 2.6e-10 —— 机制确实激活且严格局部。
- 结构指标：码本占用 L1 203/256、L2 254、L3 256；三码碰撞 0.0135；P/N 前缀命中 0.1441 / 0.0061；三角成员 L1 组均值 16.36 vs 度数匹配非成员 14.96（L2 1.65 vs 1.34）。

## 推荐效果
- Stage3 冻结协议（150 epoch，seed 42，beam 20）：`test_R@10 = 0.078839`（绝对门槛 0.065 通过），R@5 0.065760，NDCG@10 0.060915，n = 24,772。
- 用户配对对照归档基线 `TIGER_2018_beh_rq`（SID `a4aae887…`）：0.078839 vs 0.103585，**Δ = −0.024746**，95% CI [−0.027935, −0.021516]，净命中 −613（cand_only 480 / base_only 1093）→ 预登记规则（CI 下界 > 0）未通过。
- 逐步 beam（`decode_trace.npz`，`rank_mismatches = 0`）：正确 L1 进入 beam 0.3915 vs 0.5109；在两者都保住 L1 的 7,386 行上，候选 L2 存活 0.3795 vs 0.4578。损失首先发生在第一码，是量化器对融合表示的 L1 分配问题，而非 beam 宽度。
- 归因限制：本对照只检验双图编码整体，不能单独归因给超节点、额外 GGNN 参数或截面曲率。

## 证据
- run：`results/stage2_RQ-VAE/_runs/stage2_1f2f12b7ae99433d9c9dd58ddde855f9/TIGER_2018_dugR_rq/result`（item_sids sha `cf05f506…`，checkpoint sha `24584d3e…`）
- Stage3：`results/stage3_T5Train/TIGER_2018_dugR_rq/logs/Amazon_2018_Instruments/Nov-30-2026_19-18-43/test_final.json`（sha `e6ab419a…`）+ `decode_trace.npz`（sha `cc724d46…`）
- 干预/结构：`results/research/issue347/INTERVENTION_347.json`；逐步与配对：`ANALYSIS_347.json`
- 归档：`r2:genrec/138/`（42 文件，recall 块 23 键）
- VERDICT：`results/research/issue347/VERDICT_347.md`；提交 `68e3bc557`
