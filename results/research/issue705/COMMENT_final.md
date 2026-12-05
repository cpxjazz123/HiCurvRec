## #705 磁性 Laplacian 复数相位嵌入 — 负结果

**官方结果：2,166 / 24,772 hits（R@10 = 0.0874374294）**，低于 `S(ffl)=2,354`
**188 hits**，也低于 #700 最好复跑基线 2,324 **158 hits**（配对：344 gained，
502 lost）。机制已实现并生效，不是回退基线。

### 机制与激活
- 有向 forward 图：`P=D^-1 B`、`S=(P-P^T)/4`、`theta=2*pi*q*S`、`q=1`；
  Hermitian `H=A*exp(i theta)`、`L=diag(A1)-H`；16 个最小模复特征向量取
  实部/虚部 → 32 维；标准化后裁剪到 [-5,5]，`alpha=1.0` 固定替换 FFL target。
- 激活证据：`maglap_alpha=1.0`、`maglap_delta_norm=514.39`；虚部块 mean |v| =
  6.94e-4（非零）；q=0/q=1 的有向三角形谱不同；graph loss 在 ramp 内稳定
  （最大 3.1e-4）。
- 测试：44/44；包括 2 点解析、定向 3-cycle 已知谱、q=0 对称极限、dense
  reference 对照、相位固定、确定性、梯度与 trainer wiring。

### 运行
- Stage2 官方 `stage2_e03b2c337d834325a09b64f1a9012310`：1000/1000 epoch，
  SID `b04702e1…`，L3 collision 0.0342673，`l1_hard_er` 8.63818。
- Stage3 `Dec-06-2026_10-04-27`：150/150，beam 20。
- Stage4 `audit_20261205T231416Z`：PASS，archive_ready=true。
- R2：**`r2:genrec/372/`**（49 files，六件套）。

### 实现故障（已修复，未计入科学结论）
1. 第一版未裁剪目标（|coord| 最大 86）使 graph loss 达到 1e18；修复为 [-5,5]。
2. 第二版 DDP broadcast 修改临时 tensor，rank 1–3 使用未初始化目标，loss 1e24；
   修复为广播并保留 `mag_coords` 本身。两次故障 run 均记录在 `RUN_LOG.md`。

### 判定
H1（磁性相位提升 ffl 天花板）**REFUTED**；H0（剩余差距不由该机制解决）
**SUPPORTED**。ffl 仍未通过；不调参、不重跑。证据：
`results/research/issue705/`；提交见关闭评论。
