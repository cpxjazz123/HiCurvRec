## Stage2 结果（issue #369）

- run_id `stage2_9cac1ded355c4f8bbb44df93f40d8123`，1000 epochs，seed 42，四卡；33.2 s 完成。
- SID：`results/stage2_RQ-VAE/_runs/stage2_9cac1ded355c4f8bbb44df93f40d8123/TIGER_2018_hop2diff_rq/result/item_sids.json`
  sha256 `a155a0f0135fd59a3289cd0ca0573e2f2309631965ade9eaa07b2763564d86b2`。
- 三码碰撞 **0.343883**（< 0.40 闸门，通过）；L3 refinement gain 4.7088 bits。
- 分层指标（`results/stage2_RQ-VAE/TIGER_2018_hop2diff_rq/stage2_metrics/a155a0....json`）：
  L1 Hard ER 1.5633；L1 正/负前缀命中 0.4104 / 0.2625；distinct L2 前缀 588；distinct L3 三元组 6,509；
  码本占用（L1/L2/L3）= **40 / 157 / 253**。
- **诊断告警**：第一层码本只用到 40/256 个码，软分配 argmax 唯一数 28，`l1_soft_conf` 从 0.0040 升到最终 0.0730、
  perplexity 205.4。这是 H9（两跳扩散目标把粗码分布压到少数码）的实测证据，不是均匀解；按 §19g 不调参，
  记录为负向诊断，最终由 Stage3 `test_R@10` 判定。
- Conditional G3 按冻结 layer-metrics 契约为 `MISSING`，未填 0。

进入 Stage3 冻结协议（150 epochs、seed 42、beam 20）。
