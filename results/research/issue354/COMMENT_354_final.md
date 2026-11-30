## 十组交付总表（冻结口径；commit 84093f9f2）

| 组 | 机制 | Stage2 碰撞 | SID 闸门 | Stage3 test_R@10 | 产物 |
|---|---|---|---|---|---|
| 1 LETTER | 协同对比 + 码字多样性 | 0.0427 | ALLOW | 0.0851 | r2:143 |
| 2 CoST | 量化保真对比 | 0.0450 | ALLOW | 0.0781 | r2:144 |
| 3 QuaSID | 双塔协同 + CVPM + HaMR | 0.0490 | ALLOW | 0.0780 | r2:146 |
| 4 HG-Rec | Poincaré 双曲量化 | 0.0471 | ALLOW | 0.0778 | r2:147 |
| 5 Guided SID | 类别桶约束首层 | — | — | — | 数据缺口 |
| 6 DRQ | 冻结表示逐层残差 k-means | 0.0481 | ALLOW | 0.0799 | r2:148 |
| 7 R3-VAE | 参考向量 + top-K 残差 | 0.5667 | REJECT | 未入场 | 负结果 |
| 8 GRIT-VQ | 硬前向 + 半径代理 | 0.9998 | REJECT | 未入场 | 负结果 |
| 9 Rotation Trick | 旋转/缩放反传 | 0.9999 | REJECT | 未入场 | 负结果 |
| 10 QINCo | 前缀调制码本 | 0.9999 | REJECT | 未入场 | 负结果 |

- 五条 Stage3 轨迹全部 `rank_mismatches=0`（逐样本复现归档 target_rank），R2 5 件套均 VERIFY_OK。
- baseline `TIGER_2018_beh_rq` = 0.1036；五个可入场臂 0.0778–0.0851，全部低于基线，均为负结果。
- 组 5：2018 版 `items.parquet` 的 `categories`/`features` 全空（9,922/9,922），无类别属性可用；未以 title 文本替代类别。
- 组 7–10：Stage2 碰撞远超 0.40 硬门槛，§89 禁止进入 Stage3；碰撞根因与恢复方向已记录在 `results/research/issue354/REPORT_354.md`，按 §19g 不重调重跑。
