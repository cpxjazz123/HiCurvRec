# Issue #713 - DRQ 冻结单卡终点导出设备适配

## 结论

`ALIGNED`。冻结单卡入口把模型放在 CUDA，却把 `torch.from_numpy(...)` 的 CPU 目录嵌入原样交给终点 helper。`residual_kmeans_refit` 只移动自己的局部变量，随后 `get_indices` 用 CPU 输入、CUDA 参数，首个 encoder 层报设备不一致。修复在 `save_final_checkpoint_and_export` 开头把目录嵌入一次性移到模型设备，拟合与导出共用该张量；数据顺序、dtype、编码权重、质心与硬选码均未改。

## 修复前后

| 检查 | 旧 | 新 |
|---|---|---|
| CUDA 模型 + CPU 目录嵌入 | `Expected all tensors to be on the same device...` | 导出成功 |
| CUDA 原始三码 vs 独立直接参考 | — | **逐项相等** |
| 完整 SID / checkpoint 重载 | — | **逐项相等** |
| CPU fallback | — | **逐项相等** |

独立参考显式把同一 CPU 输入迁移到同一 CUDA 设备，只用逐坐标平方差、argmin 与 `r − c_selected`，不调用候选的 `get_indices` 作为预期。

## 边界与回归

- 同一次拟合的固定编码器与质心；保存/重载后三层质心、逐层索引、原始三码、完整 SID 精确一致。
- #707–#712 行为继承：DRQ 全量 **20/20**；#707 三层 binding **1 passed**。
- 隔离 diff 仅 `train_rqvae.py` 的设备迁移与新增 `tests/test_endpoint_device.py`。
- **未启动完整 Stage2 或完整 Stage3**。

候选修复提交 `38a04b05b4a6`，源码 digest `d67d71af1554995ed4f84410e24139525019d53a51fedcbfb67044e438382e90`。证据 `results/research/issue354/mechanism_evidence/TIGER_2018_drqk_rq/alignment/38a04b05b4a6__noconfig__issue713.json`；审计 `audit_ten.py` 为 ALIGNED (10/10)。
