## v57 第一段完成：标准增广 Forman + 带符号组分热时间

实现与单测已完成，target 已生成；**未训练**。

### 结果

| 项 | 值 |
|---|---:|
| `F` | `4-d_i-d_j+3T` |
| `s=mean|F|` | 35.5240357742 |
| 分量 / valid / edges | 235 / 2,052 / 3,578 |
| `F` signed min/max/mean | -139 / 3 / -35.18809 |
| `t_C` min/max/mean/var | 0.33808773 / 1.0 / 0.35290040 / 0.00184490 |
| `beta` min/max/mean | 0 / 0.52583078 / 0.05112153 |
| `P0` error | 2.37e-15 |
| moved items | 1,576 / 2,052 (76.80%) |
| edge degree Spearman | **-0.966963** |
| target SHA | `11131b3589df...` |
| tests | 9 target; 73 full tree |

### 判定：FAIL / degree-weighting equivalent

`|Spearman(Fhat, d_i+d_j)| = 0.966963 > 0.9`，触发预注册的度可分离性硬门槛；
v57 在固定 reciprocal 图上不能与度加权区分，**不进入 Stage2/SID/Stage3**。

补充：`min_heat_rank=1`；rank 检查仅对 `size>=8` 分量，违例覆盖 3.31%，未过 5%
门槛；`max t_C λ_2=1.014`。度数项方差 2000.85 vs 三角项 346.76，确认度主导。

分辨率限制：235 分量中 195 个是 dyad；最大分量 1,456 节点；仅 15 组不同
`(t_C,beta_C)`。本负例只能读作“分量级调制不可辨识/上限不足”，不能外推为
“边级曲率无效”。v55/v56 已标注为自定义 `2-T`，不是 Forman-Ricci。
