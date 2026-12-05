# Issue #712 - DRQ 导出按硬查表质心计算下一层残差

## 结论

`ALIGNED`。普通 VQ 的 straight-through 值 `x + (c − x).detach()` 在 float32 下与查表质心 `c` 不保证逐位相等。离线拟合 `drqk.py` 已直接减质心，但终点导出走后者的 `RQVAE.get_indices`，把舍入后的值传给下一层。修复在 `VQLayer.forward` 中仅当 `self.training` 为真时使用 STE 值；评估/导出路径直接返回 `F.embedding` 查得的精确码字。训练梯度因此保持不变。

## 反例

`r = 2^-24`，第一层选中 `c = 1 + 2^-23`，第二层码字 `-1`、`-1 + 2^-24`：

| 路径 | 第一层后残差 | 第二层索引 | 三码 |
|---|---|---|---|
| 旧 STE | `-1 + 2^-24` | 1 | `[0, 1, 0]` |
| 硬查表（修复） | **`-1`** | **0** | **`[0, 0, 0]`** |

独立参考只调用逐坐标平方差、argmin 与 `r − c_selected`，不调用候选量化路径。

## 验收

- 64 个普通 4-D 输入：三个层级硬索引与独立参考 **0/64 不一致**。
- 真正等距码本：**0/8 不一致**，首码恒为 0。
- 真实终点 `save_final_checkpoint_and_export`（32 个商品、三层各 4 码）：保存质心、逐层索引、原始三码、完整 SID 重载逐项相等；重载后直接参考 **equal=True**。
- #707 三层 binding **1 passed**；DRQ 全量 **18/18**。
- 训练模式仍使用 STE：输入梯度等于 1（新测试覆盖）；连续训练入口未改。
- 隔离 diff 仅 `model/layers.py` 与新增 `tests/test_export_hard_residual.py`。
- **未启动完整 Stage2 或完整 Stage3**。

候选修复提交 `badbabc45b4f`，源码 digest `ec6b70842116123390297406540709297e19dad8ee6e77309ffd9d60b1dc414f`。证据 `results/research/issue354/mechanism_evidence/TIGER_2018_drqk_rq/alignment/badbabc45b4f__noconfig__issue712.json`；审计 `audit_ten.py` 为 ALIGNED (10/10)。
