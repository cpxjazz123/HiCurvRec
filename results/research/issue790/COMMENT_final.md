@cpxjazz123 已完成 #790 AdaSID 的机制实施与对齐验收，**ALIGNED**。未启动正式 Stage2/Stage3 训练。

- 候选树：`stage2_RQ-VAE/reproduce/TIGER_2018_adasid_rq`
- 实施提交：`57d75ad79b88`
- source_digest：`1156a3242740f89148a3f5fbe65b4169853c309497ae3ff4e3440d473ec89efc`
- config_sha256：`00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64`
- 论文：arXiv:2604.23522v1；`SOURCES.md` 登记无官方仓库
- 对齐证据：`results/research/issue354/mechanism_evidence/TIGER_2018_adasid_rq/alignment/57d75ad79b88__00ed04f4b50e__issue790.json`
- 报告：`results/research/issue790/REPORT.md`

实现位置：
- `adasid.py:60-171`：`o_ij`/候选对、余弦 hinge、深度阈值 `eta`、`kappa/c_ij/a_ij`、`L_col^ada`
- `adasid.py:122-133`：`tau`、`lambda_col(tau)`、`lambda_cf(tau)`
- `adasid.py:174-236`：quantized 表示 InfoNCE、冻结协同教师与固定 32→64 正交投影
- `train_rqvae.py:284,338-350`：真实入口接线；每个真实 batch 先算 SID 再算 AdaSID 辅助项
- `model/model.py:26-39`：可选 `return_latent`；默认 forward 仍为 4-tuple

验证结果：
- `tests/test_adasid.py` + `tests/test_adasid_reload.py`：**12 passed**；覆盖独立标量/循环参考、 `g=1` 严格零、保留带非零碰撞、`c_ij`/`a_ij` 单调有界、schedule、InfoNCE、总损失与 encoder/quantized 梯度、真实 RQVAE 前向、重载 SID。
- 1-epoch 真实入口（单卡，batch 4096，seed 42）：`all_items=9922`，导出 `rows=9922`，`differing_items=0`，`collision=0.035779`；checkpoint/SID SHA 见 `results/research/issue790/SMOKE.json`。
- `audit_ten.py`：**ALIGNED 17/17，MISALIGNED 0，UNVERIFIED 0**。

论文未打印的适配值已写入 `adasid.py` 与证据 `alignment.assumptions`：`ETA=[0.18,0.24,0.30]`、full/partial margin `0.8/0.5`（取自被引 prior overlap regularizer）、`f_max=2.0`、`d_max=16`、`lambda_col_min=0.1`、`lambda_cf_max=0.1`、`T_start=1, T_end=EPOCHS`，以及 `L_col` 按 batch size 归一。首轮冒烟 `g_mean=1.0, L_col=0` 是语义门控在真实初始表示上的记录；控制样例已证明保留带内碰撞项非零。
