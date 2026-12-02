## 结论:#509 全链完成 —— 读出层 H×E×S 乘积流形把关系几何拟合成功,但对 recall 是净负(比 graphm3 −367 命中)

单次正式运行,无重跑、无多种子、无消融(§19g)。

### 链路状态

| 段 | 结果 |
|---|---|
| 实现 | `stage2_RQ-VAE/TIGER_2018_graphm3_prodcurv_rq`(从 `graphcoord/TIGER_2018_graphm3_rq` 复制);唯一改写的继承文件是 `train_rqvae.py`,新增 `curvature.py`(复用 #507 原语)、`productcurv.py`、独立 numpy 参考与两组测试 |
| 单测/变异/烟雾 | 53 passed;变异 A–D 全部被捕获;四卡 gloo 双步 `DDP_OK world=4 ... gate=[0.3336,0.3336,0.3329] c=[0.1251,0.1249]`,五参数有限非零且跨 rank 一致 |
| Stage2 | `stage2_c83ab6cb53bd4c0c8c7f426f7e9f19da`(四卡、1024/rank、全局 4096、1000 epoch、seed 42);smoke entry PASS,behavior_graph NOT_APPLICABLE |
| SID | sha256 `3ab7266f…b8bc72`;occupancy `250/255/256`,collision `0.042431`,`l1_hard_er 17.907`;准入 `allow=true`(quant `0.0665`,rank `5.67`,warnings `[]`) |
| Stage3 | `Dec-03-2026_01-39-26`,150/150 epoch,四卡,beam 20;`test_R@10 = 0.0848135`(2,101 命中),`R@5 = 0.0705635` |
| Stage4/归档 | Stage4 `PASS / archive_ready=true / issues=[]`;replay 13/13 PASS;R2 六件套 `r2:genrec/216/`(52 文件) |

### 与同目标对照(同一 24,772 行)

| 对照 | Δ命中 | Δpp |
|---|---:|---:|
| 纯内容 `base_rq` | **+8** | +0.032 |
| 欧氏同模体 `graphm3` | **−367** | **−1.482** |
| #507 `graphm3_curv2` | −217 | −0.876 |
| `graphm3_curv`(#505) | −136 | −0.549 |
| `graphwedge` / `graphm3w` | −350 / −326 | −1.413 / −1.316 |
| `graphm4` / `graphm34` / `graphffl` | −205 / −225 / −203 | −0.828 / −0.908 / −0.820 |
| `graphrecip` | −31 | −0.125 |
| R2 163 / R2 123 | −449 / −465 | −1.813 / −1.877 |

首失分解 `L1 11,862 / L2 9,468 / L3 663 / full 678`;条件 `L2|L1 = 0.2666`、`L3|L2 = 0.8074`;零命中占比 `L1 0.4788 / L2 0.8611 / L3 0.8878 / full 0.9152`;`er = 17.907`。

### 机制终态(证明机制确实被优化,而非欠拟合)

- gate `(w_H,w_E,w_S) = 0.3250 / 0.3175 / 0.3575`;曲率 `(c_-,c_+) = 0.14641 / 0.10342`(截面 `−0.1464 / +0.1034`)。
- 关系损失 epoch 501→751→1000:`0.2806 → 0.0125 → 0.00726`(约 39× 下降);逐点 coord `0.0603 → 0.0539`。
- 审计:point `0.064671`、swap Δ `+1.686e-4`;relational `0.010106`、swap Δ `+1.044e-4`(两者有界且为正)。
- 压缩半径: H max `1.370`、E max `2.123`、S max `0.949`(H/S 严格在 `R_max=2` 内)。

### 答案

- **H48(VQ 度量污染)**:按设计解除 —— 欧氏 RQ/KMeans 未改,码本反而更健康(L1 `250` vs `239`,collision `0.0424` vs `0.0713`,ER `17.91` vs `13.44`);失败不是码本塌缩。
- **H49(重尾爆炸)**:解除 —— 有界压缩/曲率使全部审计有限且 swap Δ 为正。
- **H50(乘积流形优于欧氏同模体)**:**REFUTED**。关系目标被拟合到 0.007,但 recall 比 `graphm3` 低 367 命中,与纯内容基线持平(+8)。
- **H51(null:关系项无作用)**:**REFUTED** —— SID 布局与结果都被显著改变,只是方向为负。
- **新增 H52 SUPPORTED**:读出层对成对模体距离的对齐与逐点坐标回归竞争,经 STE 重塑编码器,使 L2 前缀更碎(不同 L2 `6,237` vs `5,671`,`L2|L1 0.2666` vs `0.3490`)并损失命中,尽管 L3 碰撞更低。

因此按 issue 的阶段二条件(“一旦成立才迁移 graphwedge/m4/ffl”),跨模体迁移不启动;第一代失败不能全部归因于 VQ 度量耦合。

### 复核

交付:`results/research/issue509/VERDICT.md`、`DIAGNOSIS.md`、`HYPOTHESES.json`、`stage3_analysis.json`、`stage4_audit.json`、`replay_gen.json`、`RUN_LOG.md`。
