## #843 Part 1 完成（graphrecip K_geo v23 迁移，禁训）

**alpha ≈ 7.649e-8、w=1、gate≈1 隔离成立**：v23 公式与全部常数不变，仅重绑 `issue729` 互惠校准与
`GR.reciprocal_adjacency`。在 `w=1`/gate≈1 下幅度即 `tanh(z)`，alpha 门控中心化在该量级不生效。

| 项 | 值 |
|---|---|
| 目标 sha | `e662d6d174a637cca3f18421db79c760fbf0fdedd56b32c33b7100abc4da3fca` |
| valid / 互惠边 | `2,052 / 7,156` |
| kernel min / max / mean | `0.626079 / 1.596720 / 1.070624` |
| enhanced share | `0.477921` |
| alpha / w / gate | `7.6490523e-8 / 1.0 / 0.9999999854` |
| gain | `0.468278` |

| 参照 | Procrustes | 有效秩 |
|---|---|---|
| v18 #815 | **1.926e-8** | 31.9534855122（v23 `31.9534855124`） |
| #729 Stage-1 | 0.825032 | 31.955446 |

v23 在 graphrecip 上是 v18 的数值等价端口（raw 最大差 `2.98e-8`、coords `1.91e-6`），符合
`alpha≈7.6e-8` 的预期；与 #729 Stage-1 目标相距 0.825。`48 passed`、4-rank gloo DDP PASS、红证
（强制 balanced 分支）被捕获；零曲率 `K≡1`、入口逐位；`model/*.py` 零 diff；未启动任何
Stage2/SID/Stage3/Stage4。下一轮授权实跑应跟踪 v18 的 2,313。
