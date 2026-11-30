#343 结案

**主判据（预注册）**：候选 vs 冻结基线 beh_rq/dcb（R2 123，SID `a4aae887…`，generation
`Nov-29-2026_19-23-18`，R@10 0.103585，协议 150/beam20/seed42 一致，未重训）——候选 **0.097610**，
配对 Δ **−0.005974**，净 **−148** hits（636 仅候选 / 784 仅基线），用户 bootstrap 95% CI
**[−0.008882, −0.002907]**，**下界 < 0 → 未通过**；候选显著低于基线。

**单卡可复现重评**：0.097449（generation `17-00-25`），decode trace rank_mismatches 0。

**干预核验**：`DIFF_343.json` 仅 3 个文件变化（行为权重 0.15=0.75×0.20、从训练开始固定；其余逐字节
一致）；训练 metrics 每 epoch `behavior_weight=0.150`；辅助项 10% 梯度上限生效（aux_scale≈1e-3）。

**逐步对账（trace）**：真实 L1 入 beam 候选 0.6901 vs 基线 0.5109；条件 L2（给定 L1）0.226 vs
0.340；完整 SID 0.1189 vs 0.1247；Top10 0.0974 vs 0.1036；首掉 step1 7,676 vs 8,232、step2
13,225 vs 12,319。候选的 L1 保留更高但条件 L2 更低，最终差距由后者承载。

**事后核验**：held-out 中点对齐 MAE 1.7694/1.6306（#342 为 1.3913，基线 1.0795——更差）；
P_L1/N_L1L2 保留 0.1728/0.0530。

**产物**：Stage2 `stage2_f49363de…`（碰撞 0.0423，§63 分层记录）；Stage3 `16-50-04`（DDP 协议）
+ `17-00-25`（单卡可复现）+ decode trace；R2 **`genrec/136/`** 五件套。证据目录
`results/research/issue343/`（RUN_LOG/DIAGNOSIS/HYPOTHESES/CONTRACT/DIFF_343/ANALYSIS_343/
POSTTRAIN_343/VERDICT/INFRA_FAULTS）。

**结论**：把行为对比项降到 75% 并固定到全程，在本协议下没有带来收益；候选显著低于冻结基线。
按 issue 要求，行为项与图辅助项的归因不可分离，联合配置对基线被否定。
