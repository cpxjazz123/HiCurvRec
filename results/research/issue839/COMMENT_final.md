## #839 Part 1 完成（graphm3 v23：诊断 + 实施，禁训）

### 先纠正前提：v22 的退步不在 L2

| 指标 | v13 #797 | v22 #838 | Δ |
|---|---:|---:|---:|
| Stage2 L2 collision | **0.437714** | **0.438218** | **+0.0005** |
| L1 首失 | 12,305 | **12,092** | −213 |
| L2 首失 | **8,279** | **8,270** | −9 |
| L3 首失 | **979** | 1,177 | **+198** |
| full-SID 首失 | **865** | 979 | **+114** |
| hits | **2,344** | 2,254 | −90 |

v22 的 L2 并未退步（碰撞 +0.0005、首失 −9）；退步集中在 **L3/full**（+198/+114），
L1/L2 的 −222 抵消后净 −90。

### 根因：唯一的 v13↔v22 差异是 balanced 分支的中心化

`v13: u=z/robust_scale(z)`；`v22: u=(z−q50(z))/robust_scale(z)`。同一 gain `0.160922`、cap
`2.517`、`f_bal`、score（全正 → signed=unsigned）。0.008136 的目标旋转移动了深层码字边界。

### K_geo v23

```
z_bal = z − alpha·q50(z),  alpha = clip(negative_mass/0.1418421284, 0, 1)
```

纯流形门控、零手调。`graphm3`（`alpha=0`）恢复为 **v13 逐位一致**：目标 sha
`d9ae3212…`，raw/coords/mu/sd/valid/item_ids 全等，Procrustes `2.2e-15`；楔形 `alpha=1`
保持 v22 分支；m4/recip 走 `w=1`/gate-1 的 `tanh(z)`，中心化无关；ffl 走 `w=1`，kernel 最大
Δ `0.0`、重建目标 Δ `1.7e-15`。五模体隔离精确：只有 graphm3 改变，且改为冻结 v13 目标。

### 离线证据

- v23 m3 核权 `[0.697489, 1.165267]`、mean `0.981180`、enhanced `0.476058`；effrank
  `31.342617`（= v13）；vs v7 Procrustes `0.140754`、vs #579 `0.405172`。
- `56 passed`；4-rank gloo DDP PASS；红证（强制楔形 regime）被捕获；零曲率 `K≡1`、入口逐位；
  `model/*.py` 零 diff；未启动任何 Stage2/SID/Stage3/Stage4。

下一轮授权实跑将测量 v13 的 2,344 基线；v7 的 2,377 需要核族变更，#579 差距仍属被禁双核。
