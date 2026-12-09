# Issue #965 SimCIT v2 对齐报告

日期:2026-12-09。对象:`stage2_RQ-VAE/reproduce/TIGER_2018_simcit_rq`。仅实现与对齐证据,未启动正式 1000-epoch Stage2,未启动 Stage3。

## 1. 论文口径

- 论文:`arXiv:2506.16683v1`(《A Simple Contrastive Framework Of Item Tokenization For Generative Recommendation》),`reprodce_data/md/27_SimCIT.md` L89–126、L250;LaTeX `reprodce_data/src/2506.16683/SimCIT.tex`。
- 无官方仓库(#958 检索记录;SOURCES.md 第 61 行)。
- 机制:去掉重建/commitment/codebook 损失,单一 NT-Xent;Gumbel-softmax 软残差量化 `d_k=-||r_l-e_k||²+ε_l`、`c=softmax(d/α)`、`r_{l+1}=r_l-Σc e`、`ẑ=Σ_lΣ_k c e`;`α` 从 0.2 指数退火到约 0;推理/导出硬 `argmin`;投影头 `g(z)`/`g(ẑ)`,`τ=0.1`。

## 2. 实现

|项|值|
|---|---|
|编码器|768→512→256→128→32,ReLU,无 dropout|
|投影头|32→128→32,ReLU(论文未给宽度,已登记)|
|码本|3 层 × 256 × 32D(项目冻结规格);**每层独立**码本|
|训练损失|仅 `NT-Xent`(raw dot product,`τ=0.1`);无 decoder/recon/commit/quant 项|
|更新|Adam `lr=1e-4`,`weight_decay=0`;每个 mini-batch `optimizer.step()` + 常量 `LambdaLR.step()`;batch 4096,3 step/epoch,`total_steps=3000`|
|α|`α(t)=0.2·(1e-4/0.2)^(t/2999)`;诊断运行也按冻结 3000 step 采样,不压缩|
|导出|硬 `argmin` + 第四位 collision counter|

### 坍缩修复(按 Issue 要求,记录在案)

1. **首版共享 256×32 码本**:50-epoch 哨兵 active `[48,13,7]`、collision 0.948、loss 恒 8.03。改为每层独立 256×32 码本(论文 "shared across the three levels" 在单视图/256 码下不可用);改后 1-epoch active `[212,232,237]`。
2. **latent 尺度失配**:Sentence-T5 编码器输出 std≈7e-3,平方距离≈3e-3,`α=0.2` 时 softmax 均匀,码本零梯度(loss 恒 8.0305)。加入训练集均值/方差标准化(checkpoint buffers,输入归一化属可放松耦合),loss 开始下降(22→5.74)。
3. **α 诊断口径**:1/50-epoch 诊断原先按自身总 step 退火,导致 α 在诊断内降到 1e-4;改为始终按冻结 1000-epoch(3000 step)采样,诊断反映正式训练动力学。

## 3. 测试

`genrec_env_v2/bin/python3.9 -m pytest stage2_RQ-VAE/reproduce/TIGER_2018_simcit_rq/tests -q` → **10 passed**。

覆盖:`α→0` 退化为硬 argmin;`c_l^k` 归一化与残差递推;NT-Xent 与独立 NumPy 实现一致;投影头/编码器/码本梯度;硬导出与 checkpoint 重载一致;每 batch 一次 optimizer step;无 decoder/重建路径;latent 标准化。

## 4. 1-epoch scale audit

`results/research/issue965/scale_audit.json`

|项|值|
|---|---|
|contrastive loss|89.5806|
|reconstruction / quantization|0 / 0(论文明确不存在)|
|grad share(encoder/projection/quantizer)|0.9985 / 0.0525 / 0.0032|
|collision|0.271820|
|active codes|212 / 232 / 237|
|perplexity|39.62 / 48.38 / 74.93|
|K_eff|17.5603|
|reload 差异|0|

失衡核查:`normalization_checked=true`;唯一优化信号是对比损失,recon/quant 作为"论文不存在"的零项登记,`imbalance_note` 已写入证据。

## 5. 50-epoch 动力学哨兵

`results/research/issue965/dynamics_sentinel.json`

|epoch|collision|active|contrastive|α|
|---|---|---|---|---|
|5|0.6089|3,880|22.17|0.1930|
|10|0.5236|4,727|11.28|0.1858|
|20|0.5202|4,761|7.40|0.1722|
|30|0.4437|5,520|6.42|0.1596|
|40|0.3973|5,979|5.98|0.1479|
|50|**0.3551**|**6,399**|**5.74**|0.1371|

终点诊断:active `[116,162,204]`,perplexity `23.55/42.45/82.49`,`O_pi` 0.0679,`K_eff=14.73`,`σ²=6.36e-5`,checkpoint 重载差异 **0**。collision 0.355 < 0.40、K_eff 14.73 > 1.1,未触发退化门槛;趋势单调改善。

## 6. v2 对齐证据

- 候选提交 `351d7f0e0279`;`source_digest 738b1e54…d3ae79`;config `f705a56c…00cc90`。
- 证据:`results/research/issue354/mechanism_evidence/TIGER_2018_simcit_rq/alignment/351d7f0e0279__f705a56c3187__arXiv_2506.16683v1.json`
- `reference.artifacts`:`reprodce_data/md/27_SimCIT.md`(`f55f0fe6…`)、`reprodce_data/src/2506.16683/SimCIT.tex`(`d2ba5706…`)。
- `adaptation_level=approximate_adaptation`;`information_loss`:多视图→单文本视图、K=48→256、latent 96→32、batch 256→4096、共享→每层码本、投影头宽度未定。
- `audit_ten.py --all`:**SimCIT [ALIGNED]**,全仓 **25/25 ALIGNED**。

## 7. 判定

机制在真实训练/导出路径上完成对齐,判 **ALIGNED**。未启动正式 Stage2/Stage3;实验记录留空。
