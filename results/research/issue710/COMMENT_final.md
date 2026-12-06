## #710 SignedGeodesicRecipRQ — c≈0, negative

**官方结果：2,105 / 24,772 hits（R@10 = 0.0849749717）**，低于
`S(recip)=2,162` **57 hits**，也低于冻结 baseline **27 hits**；高于 base_rq
**12 hits**，低于 R2 163/123（−445 / −461）。

### 机制激活
- c 初值 0 → 末值 **0.0002631575**；正曲率分支调用 1,499 次、负 0、零分支
  1,501 次。
- `c_grad` 在首个激活 epoch 为 2.68e-3，之后为 0：精确测地距离在 c=0 处没有
  线性曲率项，c 停在极小值。按 issue 的 `c≈0` 分支，这是负结论，不视为通过。
- 44/44 测试通过；c=0 损失与冻结基线逐位一致；4-rank gloo `DDP_OK world=4`。

### 训练与产物
- Stage2 `stage2_46454e760b994e9895366ad28236ea7d`：1000/1000 四卡，SID
  `9a76402e…`，L3 collision 0.0486797，`l1_hard_er` 15.30758，occupancy
  253/255/256；quant error 0.2285、effective rank 12.67（诊断警告）。
- Stage3 `Dec-06-2026_11-02-24`：150/150，beam 20。
- Stage4 `audit_20261206T001105Z`：PASS，archive_ready=true，issues=[]。
- R2：**`r2:genrec/374/`**（49 files，六件套）。

### 判定
c≈0 且未达 `S(recip)`：记录负结果并关闭。H1 refuted，H0 supported；不调参、
不重跑。证据：`results/research/issue710/`；提交见关闭评论。
