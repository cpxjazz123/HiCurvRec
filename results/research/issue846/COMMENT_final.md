## #846 Part 1 完成（graphffl 有向 v23 迁移，禁训）

**alpha=0、w=1、gate=0 隔离成立**：v23 公式与全部常数不变，仅重绑 `issue600` 有向 FFL 校准与
`GF.ffl_adjacency`。`w=1` 使幅度为 `tanh(z)`，alpha 门控中心化不生效。

| 项 | 值 |
|---|---|
| 目标 sha | `e2db5b2807cecc35ee3d6fe13445e976d5880666317a04d268e1c661768e4cbd`（与 v20 #826 / v9 #774 **逐位一致**） |
| valid / FFL 边 | `6,883 / 71,310` |
| kernel min / max / mean | `0.820345 / 1.195005 / 0.965694` |
| enhanced share | `0.410630` |
| alpha / w / gate | `0.0 / 1.0 / 0.0` |
| gain | `0.198030` |

| 参照 | Procrustes | 有效秩 |
|---|---|---|
| v20 #826 | **2.356e-15** | 4.240253（相同） |
| v9 #774 | **2.356e-15** | 4.240253（相同） |
| v18 #822 | 0.058336 | 4.216028 |

v23 在有向 graphffl 上是 v20/v9 的逐位等价端口（同一目标 sha），有向邻接保持非对称、无自环。
五模体 v23 端口至此全部完成：wedge（alpha=1 不变）、m3（=v13，2,414）、recip（v18 数值等价）、
m4/ffl（w=1 tanh 不变）。`57 passed`、4-rank gloo DDP PASS、红证（强制 alpha=1）被捕获；零曲率
`K≡1`、入口逐位；`model/*.py` 零 diff；未启动任何 Stage2/SID/Stage3/Stage4。下一轮实跑应复现
v20/v9 的 2,437。
