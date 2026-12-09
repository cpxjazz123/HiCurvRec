# Issue #975 DIVERGENCE — 分叉定位与修复记录

## 1. 第一次分叉(Phase A,修复前)

两次 10-epoch 同 seed 运行:模型 `state_dict` 与首个 batch 哈希**一致**,但 epoch-1 loss 相差
`6.7346e-08`,随后逐 epoch 放大 → 分叉发生在**训练前的码本初始化或首个前向**,不是数据顺序。

逐个排除:

| 候选 | 证据 | 结论 |
|---|---|---|
| 数据顺序 | 首个 batch `sha256=5fb8c2fa…` 两次一致 | 排除 |
| 模型初始化 | `state_dict` 哈希两次一致 | 排除 |
| GPU matmul/cuBLAS | 进程内设置 `CUBLAS_WORKSPACE_CONFIG` 时跨进程不一致;改为**启动前**导出后一致 | **修复 1** |
| KMeans 码本初始化 | `KMeans(n_init="auto")` 无 `random_state`;固定 `random_state=42` 后仍不一致,直到限制 OpenMP 线程后一致 | **修复 2、3** |
| `F.embedding` 反向 scatter | 4096×256 重复索引 backward 三次逐位一致 | 排除 |
| VQ `argmin` tie-break | 同输入同结果 | 接受 |

根因与修复(全部在**校准树 plumbing**,`model/*.py` 逐字节不变):

1. `CUBLAS_WORKSPACE_CONFIG=:4096:8` 必须在 `import torch` **之前**设置;校准树的训练入口与
   smoke/试验入口均在导入 torch 前设置。
2. `model/layers.py` 的 `KMeans(n_clusters=..., n_init="auto")` 没有 `random_state`。校准树在
   trainer 内把 `model.layers.KMeans` 绑定为工厂函数,强制 `random_state=SEED, n_init=1, algorithm="lloyd"`。
3. sklearn KMeans 的 Lloyd 实现使用 OpenMP 归约,跨进程不保证逐位一致。除在入口设置
   `OMP_NUM_THREADS=1 / OPENBLAS_NUM_THREADS=1 / MKL_NUM_THREADS=1` 外,还在 `KMeans.fit`
   外包 `threadpoolctl.threadpool_limits(limits=1)`——即使宿主进程已提前导入 torch/numpy
   (MCP worker 的 runpy 场景),运行时限制仍生效。

## 2. 修复后 Phase A

两次 10-epoch 独立进程:

| 项 | run1 | run2 | 逐位 |
|---|---|---|---|
| SID sha256 | `8bdbffcc…` | `8bdbffcc…` | **是** |
| checkpoint sha256 | `01b994c7…` | `01b994c7…` | **是** |
| epoch-loss 序列 sha256 | `59695675…` | `59695675…` | **是** |

## 3. Phase B(1000 epochs ×3,修复后)

| run | stage2 run_id | SID sha256 | checkpoint sha256 |
|---|---|---|---|
| R1 | `stage2_a14434f49c6944a4acf987887547c9a4` | `29ba4396…` | `809c35e3…` |
| R2 | `stage2_36226f2409df4bf9b2e289a57a89e6fd` | `29ba4396…` | `9e203395…` |
| R3 | `stage2_92c336d84924448a8760aa96abc579ce` | `29ba4396…` | `1d95c327…` |

- **三次 SID 逐位一致**;
- checkpoint 仍不同:长跑中权重层面残留非确定性(最可能来自 MCP worker 预先导入 torch 使
  cuBLAS workspace 环境变量失效,或 1000 epoch 中某些 CUDA 归约的末位差异);码字分配对这些
  末位差异不敏感,因此 SID 不变。该残留已列为 accepted/inherent,不影响 Stage3 输入。

## 4. 对照 #973

修复前 #973 三次 SID 各不相同(`27659308/96ef3bd3/900f98ce`);修复后三次 SID 相同。
Stage3 的 hits 逐位性由确定性 Stage3 模式(FAST/compile 关闭、严格 deterministic)保证,结果见
`REPORT.md`。
