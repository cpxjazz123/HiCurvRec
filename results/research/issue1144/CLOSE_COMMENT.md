## 结论:PREFIX_CHANNEL_CLOSED(D1/D2/D3 已修复)

| gate | observed | pass |
|---|---:|---|
| `reassigned in [0.03,0.10]` | 0.037037 | yes |
| `advantage >=0.02` | -0.015840 | **no** |
| `p <0.05` | 0.784346 | **no** |
| `degree_jaccard <=0.80` | 1.000000 | **no** |
| degree controls nondegenerate | 28 sets | yes |

- D1:Hungarian 映射独立 centers → Phase 1 L1 索引;256 项唯一;fit NN `0.129630` vs 随机 `0.003906`。
- D2:`eta=0.0676875`(delta_dist median `0.0676875`,delta_cut median `1.0`);改派 `0.037037` 进入窗口。
- D3:带符号 `c=exp(clip(z,-3,3))`;`|rho|=0.051238<=0.3`;度匹配对照 `28` 个不同 moved set,不再退化。
- 观测 cut reduction `0.002192`;advantage `-0.015840`;pooled `p=0.784346`;Jaccard `1.0`。
- 无 D1/D2/D3 缺陷下,按 Issue 规则关闭 Forman/L1 前缀通道;不重跑、不调 `eta`/clip/split/阈值。
- 全树 **75 passed**;pairswap **11 passed**;target 逐位未动;L2/L3 逐位不变;无训练。
