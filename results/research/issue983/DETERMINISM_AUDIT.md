# Issue #983 DETERMINISM_AUDIT — shared Stage2 infrastructure

| 随机源 | 处理 | 状态 |
|---|---|---|
| cuBLAS workspace | 外层 `run_det.py` 在 import torch 前设 `:4096:8` | fixed |
| Python/NumPy/Torch/CUDA seed | `core.seed_everything` | fixed |
| `PYTHONHASHSEED` | 外层子进程环境 | fixed |
| `torch.use_deterministic_algorithms` | 严格 True,目标 `set_seed` 后再次强制 | fixed |
| TF32 / matmul precision | `allow_tf32=False` 两侧、`highest` | fixed |
| cuDNN benchmark | False, deterministic True | fixed |
| DataLoader shuffle/worker | 显式 generator + worker_init;代表性 ARM workers=0 | fixed |
| sklearn KMeans | 全局工厂 `random_state=seed, n_init=1, lloyd` + threadpool 1 | fixed |
| GPU argmin/tie-break | 同输入同设备;本轮 Phase A 未观察到分叉 | accepted |
| cuDNN/backward 末位残余 | checkpoint 可不同;判定只看 loss/SID/SID 哈希 | accepted |

零 diff:`TIGER_2018_base_rq_deterministic_calib_rq/model/*.py` 与 `TIGER_2018_simcit_rq/model/*.py` 未被本 Issue 修改;改动仅在 `tools/research/determinism/`。

## Runtime

- 严格模式 base 10 epoch:6.035/5.966 s(约 0.60 s/epoch,含单线程 KMeans 初始化)。
- 同 ARM FAST/TF32:5.771 s;严格模式约 **+4%**(Stage2)。
- #975 的 Stage3 确定性模式(compile 关闭)约 **2.5×** FAST;Stage2 的代价主要来自单线程 sklearn,不改变 GPU 训练。
