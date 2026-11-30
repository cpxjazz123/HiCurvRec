# #349 Stage2 完成（闸门通过）

- run `stage2_a4685fa0e31e4cfd97d70759cb1cde12`；1000 epoch，单卡全局 batch 4096，seed 42。
- 训练器三码碰撞 0.0467；checkpoint 复算导出 `tokens_match = true`、`same_l3 = 1.0`。
- `sid_quality`：**ALLOW** — collision 0.0462 < 0.40；quant_error 0.0405（带内 0.035–0.100）；effective_rank 6.44（≤8），无告警。
- §63 分层记录：L1 hard ER 121.13、refinement gain 0.953 bits、conditional G3 0.850 bits、P/N = 0.1455 / 0.00676。
- 激活探针（`ACTIVATION_349.json`，checkpoint `62c8bd84…`）：门控 756 锚点 / 45,360 四元组（CN 101–241）；一步辅助梯度上限生效（scale 5.95e-4，原始 aux/native 比值 168 → 压到 10% 内）；留出 1,512 四元组上最终编码器与图测地目标的标准化相关仅 **r = 0.073**（z_e std 0.879 vs 目标 0.980）——
  说明辅助信号**有效但弱**，这本身是"中点监督是否被 10% 上限限制"的直接证据（H2）。
- 机制/激活/下游将分开报告；Stage3 已按冻结协议派发（variant `TIGER_2018_midgate_rq`）。
