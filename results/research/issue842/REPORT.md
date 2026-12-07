# Issue #842 — ReSID GAOQ 在 TIGER_2018_resid_rq 的实现与对齐

## 身份

| 项 | 值 |
|---|---|
| ARM | `stage2_RQ-VAE/reproduce/TIGER_2018_resid_rq` |
| 论文 | `arXiv:2602.02338v1` · `reprodce_data/md/22_ReSID.md` |
| 作者代码 | `https://github.com/FuCongResearchSquad/ReSID` @ `45c1c6a23a370256d07be6e34cde20ff05a3686b`(`model/gaoq.py`、`config/gaoq.yaml`) |
| 候选提交 | `d4f26d8a138542bc52796527690cd327574ab212` |
| 配置 | `config/train_config.json`,sha256 `10a410e1de5a…` |
| 证据 | `.../mechanism_evidence/TIGER_2018_resid_rq/alignment/d4f26d8a1385__10a410e1de5a__issue842.json` |

## 实现(逐项对照 `model/gaoq.py` L49–267 与 `config/gaoq.yaml`)

1. **Level-1 balanced K-Means**:`b1=32`;`_make_kmeans` 在 `use_balancedkmeans=True` 时用 `KMeansConstrained(size_min=N//b1, size_max=+1, n_init=3, random_state=0)`,9,922 项得到 310/311 的桶。
2. **Level-2 QR 全局锚点 + 匈牙利**:`g2=64`,`np.random.seed(0)` → `A~N(0,1)^{768×64}` → `Q,_=qr(A)` → `global2_centers=Q.T`;每个 Level-1 桶做 `b2=64` balanced K-Means,`sub_centers - level1_center` 与锚点按 L2 归一化余弦 + `linear_sum_assignment(-S)` 匹配,再对全局 ID 连续重编号。
3. **Level-3 冲突定宽 + 匹配**:`b3 = max |{(cb1,cb2)}| = 5`,`g3=b3=5`,`global3_centers` 同法 QR;按 `(cb1,cb2)` 分桶,`x - level2_center` 与 5 个锚点做匈牙利,输出 1-based 三码。
4. **入口**:`train_rqvae.py` 加载冻结 `sentence_t5.npy`,做一次确定性 GAOQ 拟合(约 59 s),导出 `sids_for_hgrec.npy`(9922×4,含第 4 位固定计数器)与 `item_sids.json`,保存 `rqvae_best.pth`(Level-1/2 中心、QR 锚点、每桶映射与 transductive 分配);epoch 循环只按冻结预算重记同一拟合状态,不伪造梯度步。

## 近似适配(v2 §5.1)

- `adaptation_level = approximate_adaptation`:作者用 FAMAE 多字段嵌入(`store/cate1-3`)作为 GAOQ 输入;Amazon-2018 无 categories,本树直接使用冻结 768-d `sentence_t5.npy`,`l2norm=false`(与 `gaoq.yaml` 一致)。
- 数据边界:GAOQ 对**全量 9,922 个物品的内容向量**做转导聚类/匹配,不读取任何交互、valid 或 test 行;`information_loss` 已记录 FAMAE 语义字段缺失与转导分配。
- `parameter_alignment` 登记 `b1/b2/g2/l2norm/use_balancedkmeans` 与 `batch_size/lr/step_per_epoch/loss_weights`(离线算法:batch/lr 不适用,step 为一次拟合)。

## 验证

| 项 | 值 |
|---|---|
| 作者代码同输入比对(9,922×768,同解释器) | **0 差异行 / 0 差异单元**;两边均 ~59 s,`b3=5` |
| Level-1 balanced 桶大小偏差 | **0**(310/311) |
| QR 锚点正交性 / 确定性 | `8.88e-16` / `0` |
| 匈牙利 vs scipy 最优 | rows/cols/similarity 误差全 **0** |
| 重复拟合确定性(200×64) | 0 |
| 三码唯一性 / 碰撞率 | **9922/9922 / 0.0** |
| 真实入口(EPOCHS=1) | 拟合 59 s,导出 `[9922,4]`,`unique_after_extend=9922`,`collision=0` |
| checkpoint 重载 | **differing_items = 0**(vs npy 与 JSON) |
| 诊断(post-fit) | active **32/64/5**;perplexity 32.00/63.99/5.00;`O_π` 0.0313/0.0156/0.2000;`K_eff` **32.00/63.98/5.00**;`σ²` 逐层 Var(Z) |
| 量化畸变 | mean squared L2 = **0.05707** |
| 单元测试 | `pytest tests/test_resid.py -q` → **9 passed** |

`k_means_constrained` 的 PyPI 0.7.3 wheel 按 numpy 1.x ABI 构建,在本项目 numpy 2.0.2 解释器下报 dtype 不兼容;已用 `pip install --no-build-isolation --no-binary :all: --force-reinstall k-means-constrained` 重建并安装到 `genrec_env_v2`(候选 `resid.make_kmeans` 在导入失败时报出该命令)。

## 判定与约束

- `python3 .agent/skills/ten-mechanism-repro/scripts/audit_ten.py` → **ReSID ALIGNED**,全仓 **21/21 ALIGNED**(ACCEPTANCE 已登记第 21 个机制)。
- 该臂为离线非梯度机制,`scale_audit` 如实记录 `losses.reconstruction=0.05707`、`grad_norm_share.reconstruction=1.0`(无梯度项),`dynamics_sentinel` 仅 1 个确定性拟合,audit 给出非阻断的 1-epoch 覆盖提示。
- 未启动正式 Stage2(1000 epoch)或 Stage3;未新建其他候选树。
- #841 追加 SOURCES.md 导致 14 份旧证据的 `SOURCES.md` 哈希漂移;已按“同一候选/配置/行为,仅刷新引用哈希”的方式写出 `*__issue841-refresh.json`(原文件保留),审计恢复 21/21。
