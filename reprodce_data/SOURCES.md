# 十机制来源清单（论文版本 + 官方代码 commit + 参考函数）

固定口径：每组的论文版本、代码 commit 与参考函数/公式在此登记；机制验收证据必须引用本表的条目。
代码为浅克隆，commit 只作核对用途；`reprodce_data/md/` 是 pandoc 转换（公式逐字来自 LaTeX 源，非 OCR）。

| # | 机制 | 论文（版本/文件） | 官方代码（URL @ commit） | 参考函数 / 公式 | 与复现目标的对应关系 |
|---|---|---|---|---|---|
| 1 | LETTER | arXiv:2405.07314v3 · `md/01_LETTER.md` | https://github.com/HonghuiBao2000/LETTER @ `8d0154e28de37dbb6e24871c508ad8ddb1921cda` | 语义正则 `L_Sem = L_Recon + L_RQ-VAE`（式 4）；多样性约束（论文式 (4) 的约束聚类 + 同簇码字对比）；`quantizer*`/`loss*` 中的对应实现 | `reproduce/TIGER_2018_letter5_rq` 实现约束首层桶 + 同簇对比；注意仓库中 letter5 的多样性项需按论文式 (4) 口径核对 |
| 2 | CoST | arXiv:2404.14774v2 · `md/02_CoST.md` | 无官方仓库 | 式：`L_re = L_mse + L_rq`，`L_rq` 含 sg() 提交项；`L_cl` 批内 InfoNCE；`L_co = α L_cl + L_rq` | `reproduce/TIGER_2018_cost3_rq`；按式 (3)-(5) 核对 InfoNCE 的正负样本构造与温度 |
| 3 | QuaSID | arXiv:2603.00632v1 · `md/03_QuaSID.md` | 无官方仓库 | 式 (6)-(11)：qualification-aware 冲突/资格项、CVPM 与 HaMR margin | `reproduce/TIGER_2018_quasid2_rq`；核对碰撞资格权重、margin 与双塔协同项 |
| 4 | HG-Rec | ICML'26 PMLR v306 `zhang26ht` · `papers/04_HG-Rec.pdf` · `md/04_HG-Rec.md` | 无官方仓库（论文声明代码 https://github.com/zar123123/HG-Rec，未在 arXiv/PMLR 源中给出 commit） | 式 (1)-(8) 与 Algorithm 1：Poincaré 距离、exp/log 映射、切空间残差、双曲损失 `L^H_recon + L^H_rqvae`；式 (11)-(12) 的 `K_ℓ ∝ K_1 γ^ℓ` | `reproduce/TIGER_2018_hgrec3_rq`；**另受 #436 验收契约约束**：真实流形约束、零点/重合有限梯度、逐层距离与残差对账、重载 checkpoint 复算 SID、冻结 Stage3 `a0780aa6…` |
| 5 | Guided SID | arXiv:2609.22227v1《Guiding the coarse levels of semantic IDs makes the fine levels learnable》· `md/05_GuidedSID.md` · `papers/05_GuidedSID_2609.22227.pdf` | 无官方仓库 | 粗层按可映射类别属性分桶（替换首层最近邻分配），细层保持 RQ；类别文本入 prompt 的协同设计 | `reproduce/TIGER_2018_guided_rq`；**辅助参考**：CAT-ID2 arXiv:2511.01461（`papers/05_GuidedSID_CAT-ID2.pdf`、`code/CAT-ID2@99bc2d60…`）只用于类别树 ID 的构造参考，不是本组论文口径 |
| 6 | DRQ | arXiv:2606.01844v1 · `md/06_DRQ.md` | 无官方仓库 | overlap 核 `K(c_i,c_j)=exp(-‖c_i-c_j‖²/4σ²)`、`O_π`、`K_eff=1/O_π`、`L = E[‖x-D(E(x))‖²] + λ L_contrastive` | `reproduce/TIGER_2018_drqk_rq`；核对解耦码本与 overlap/K_eff 项的实际接入 |
| 7 | R3-VAE | arXiv:2604.11440v3 · `md/07_R3-VAE.md` | 无官方仓库 | 参考向量引导的评分残差量化、SC/PD 损失（论文式） | `reproduce/TIGER_2018_r3_rq`；核对参考向量与评分向量在码本/残差中的角色及 SC/PD 损失路径 |
| 8 | GRIT-VQ | arXiv:2602.01140 · `md/08_GRIT-VQ.md`（CPAL 2026） | 无官方仓库 | 广义半径 `r` 的有界化、积分码本变换（paper Sec. 4.3 的共享线性变换）、直通梯度 | `reproduce/TIGER_2018_grit3_rq`；grit3 已含 sigmoid 半径界（旧 unbounded 树 0.9998 拒） |
| 9 | Rotation Trick | arXiv:2410.06424v2 · `md/09_RotationTrick.md` | https://github.com/cfifty/rotation_trick @ `99104924a2a61d393be30567ee8a47b350050622` | `VQVAE.get_very_efficient_rotation` 与 `forward(rot=True)`（该 commit 的 `src/models/vq_vae.py` L104-L156） | `reproduce/TIGER_2018_rot2_rq`；反传必须与作者式 `e − 2(e·w)w + 2(e·u)qn` 的 VJP 一致（#623/#625/#628/#630 已逐项对齐并测试） |
| 10 | QINCo | arXiv:2401.14732 · `md/10_QINCo.md` | https://github.com/facebookresearch/Qinco @ `5a324954d5c9b3700d4407d6cc24c3db6e52890e` | 式 (2)-(3)：`min_k ‖r^m − f_{θ_m}(x̂^m, c̄_k^m)‖²`，逐候选条件码本 | `reproduce/TIGER_2018_qinco3_rq`；注意 #385 曾指出共享 Linear 平移不满足逐候选非线性，**候选必须是逐候选独立网络** |

## 补充论文（#743，2026-12-06）

| # | 机制 | 论文（版本/文件） | 官方代码（URL @ commit） | 参考函数 / 公式 | 与十机制的关系 |
|---|---|---|---|---|---|
| 11 | HypRQ-VAE | arXiv:2609.03369v1 · `papers/11_HypRQ-VAE.pdf` · `src/2609.03369/` · `md/11_HypRQ-VAE.md` | https://github.com/wulongfeng/HypRQ-VAE @ `1774564fe89e816e0de56efd9a495b9541a85793` | 双曲 Poincaré 球上的语义 ID 索引；论文中的 exp/log、Möbius 残差与 RQ 码本目标 | 双曲/曲率向量量化参考；未进入十机制候选树 |
| 12 | Geometry-Aware Hyperbolic RQ-VAE（GHRQ-VAE） | arXiv:2609.26342v2 · `papers/12_GeometryAwareHyperbolicRQVAE.pdf` · `src/2609.26342/` · `md/12_GeometryAwareHyperbolicRQVAE.md` | https://github.com/Sland0r/GHRQ-VAE @ `58b7d1ca018d97ac7cf75febb8c10c3a4e4cc7aa`（论文/LaTeX 未内嵌仓库链接，公开检索确认） | HRA 的 Möbius 残差重组、d-HSTE 与 block-level gradient routing | 双曲/曲率向量量化参考；未进入十机制候选树 |

## 补充论文（#760，2026-12-06）

| # | 机制 | 论文（版本/文件） | 官方代码（URL @ commit） | 参考函数 / 公式 | 与十机制的关系 |
|---|---|---|---|---|---|
| 13 | SDQ-VAE | arXiv:2612.01219 · `papers/13_SDQ-VAE.pdf` · `src/2612.01219/` · `md/13_SDQ-VAE.md` | https://github.com/MTandHJ/SDQ @ `7c1eff47dd398beb2061d56236104bed382adad1` | 图扩散前向/反向、残差周期与 SDQ-KMeans/SDQ-VAE 量化目标 | RQ-VAE / SID 结构扩散参考；未进入十机制候选树 |
| 14 | SimVQ / SimRQ | arXiv:2411.02038（ICCV 2025）· `papers/14_SimVQ.pdf` · `src/2411.02038/` · `md/14_SimVQ.md` | https://github.com/youngsheen/SimVQ @ `d8bd94d9ca30273c8bab1b4194d8e1dc0b9d3f70` | 单线性层码本变换、SimVQ 表示坍缩修复 | 通用 VQ 参考；未进入十机制候选树 |
| 15 | DIGER | arXiv:2601.19711（SIGIR 2026）· `papers/15_DIGER.pdf` · `src/2601.19711/` · `md/15_DIGER.md` | https://github.com/junchen-fu/DIGER @ `263487334a2cec5f5570048b0499a3722d089841` | 可微 semantic IDs、端到端 SID 生成与推荐目标 | 可微 SID 参考；未进入十机制候选树 |
| 16 | RQ-OPQ (OneSearch) | arXiv:2509.03236 · `papers/16_RQ-OPQ.pdf` · `src/2509.03236/` · `md/16_RQ-OPQ.md` | https://github.com/benchen4395/onesearch-family @ `1fbb444bad60d0548d022089981ebc4629a1afe9`（`rq-opq/`） | RQ-OPQ 码本/残差量化与统一搜索框架 | RQ / OPQ 参考；未进入十机制候选树 |
| 17 | HyperVQ | arXiv:2403.13015（TMLR）· `papers/17_HyperVQ.pdf` · `src/2403.13015/source.html`（arXiv HTML；e-print 仅 PDF）· `md/17_HyperVQ.md` | **无官方仓库**（论文与 arXiv 元数据未给出；已检索 GitHub/论文正文） | MLR-based vector quantization in hyperbolic space；Poincaré 切空间/指数映射与码本 | 双曲 VQ 参考；未进入十机制候选树 |

## 补充论文（#789，2026-12-07）

| # | 机制 | 论文（版本/文件） | 官方代码（URL @ commit） | 参考函数 / 公式 | 与十机制的关系 |
|---|---|---|---|---|---|
| 18 | AdaSID | arXiv:2604.23522v1《Beyond Static Collision Handling: Adaptive Semantic ID Learning for Multimodal Recommendation at Industrial Scale》· `papers/18_AdaSID.pdf` · `src/2604.23522/` · `md/18_AdaSID.md` | **无官方仓库**（论文/LaTeX 源未给出仓库链接；公开 GitHub 检索未见官方实现） | 语义自适应重叠松弛、load-adaptive collision strengthening、progress-adaptive objective rebalancing；`L_col^ada`、`L_cf`（InfoNCE）与总目标 `L_rec + L_rq + λ_col(τ)L_col^ada + λ_cf(τ)L_cf` | SID 碰撞处理参考；未进入十机制候选树 |
| 19 | MME-SID（MM-RQ-VAE） | arXiv:2509.02017v1（CIKM 2025）《Empowering Large Language Model for Sequential Recommendation via Multimodal Embeddings and Semantic IDs》· `papers/19_MME-SID.pdf` · `src/2509.02017/` · `md/19_MME-SID.md` | https://github.com/Applied-Machine-Learning-Lab/MME-SID @ `691b4604d548be8de4ce6f98626ce62a58480591` | MM-RQ-VAE 多模态 tokenizer、逐层残差量化 SID、LLM 序列推荐微调；RQ 重建/码本损失与 SID 生成路径 | 多模态 SID 参考；未进入十机制候选树 |
| 20 | HiD-VAE | arXiv:2508.04618v2《HiD-VAE: Interpretable Generative Recommendation via Hierarchical and Disentangled Semantic IDs》· `papers/20_HiD-VAE.pdf` · `src/2508.04618/` · `md/20_HiD-VAE.md` | **无可用官方仓库**：论文匿名链接 `https://anonymous.4open.science/r/HiD-VAE-84B2` 返回 HTTP 410（2026-12-07），GitHub 检索亦未见官方仓库 | 层级 tag 生成、RQ-VAE 层级表示、uniqueness loss 与解耦；层级监督与生成式推荐目标 | 层级/可解释 SID 参考；未进入十机制候选树 |
| 21 | DiscRec | arXiv:2506.15576v2《DiscRec: Disentangled Semantic-Collaborative Modeling for Generative Recommendation》· `papers/21_DiscRec.pdf` · `src/2506.15576/` · `md/21_DiscRec.md` | https://github.com/Ten-Mao/DiscRec @ `7cc75ce37655b490859fc451f9359b9dc7258caa` | 语义-协同解耦建模、RQ tokenizer 的 `L_T`、生成式推荐训练目标与解耦约束 | 语义/协同解耦 SID 参考；未进入十机制候选树 |

**DRQ-VAE+CL 核对（#789）**：`md/06_DRQ.md` 已包含完整对比学习段落，公式 `L = E_{x∼D}[‖x-D_θ(E_φ(x))‖²] + λL_contrastive`、InfoNCE 定义以及 Alignment/Uniformity 说明均与 `src/2606.01844/` 源文件逐字一致，无缺段。

## 补充论文（#841，2026-12-08）

| # | 机制 | 论文（版本/文件） | 官方代码（URL @ commit） | 参考函数 / 公式 | 与十机制的关系 |
|---|---|---|---|---|---|
| 22 | ReSID | arXiv:2602.02338v1《Rethinking Generative Recommender Tokenizer: Recsys-Native Encoding and Semantic Quantization Beyond LLMs》· `papers/22_ReSID.pdf` · `src/2602.02338/` · `md/22_ReSID.md` | https://github.com/FuCongResearchSquad/ReSID @ `45c1c6a23a370256d07be6e34cde20ff05a3686b` | `model/gaoq.py::GAOQ.gaoq`（L104）：逐层 balanced KMeans + 全局正交参考方向（QR 取 `Q.T`）+ `match_embeddings_hungarian`（L80）按余弦做匈牙利匹配；`model/famae.py::FAMAE.forward`（L49）与 `calculate_loss`（L85）：字段级掩码重建。论文目标 `H(z|C) + I(z;C_{<l}|c_l) + H(c_l)`（Eq. obj）及其熵约束 | 新一批 Stage 2 RQ/SID 区分度参考；尚未建候选树 |
| 23 | CARE | arXiv:2611.20721v1《CARE: Contrastive-Anchored Residual Encoding with Listwise Reconstruction for Retrieval-Oriented Semantic IDs》· `papers/23_CARE.pdf` · `src/2611.20721/` · `md/23_CARE.md` | **无官方仓库**（arXiv 源与检索均未见作者代码；论文脚注仅引用其量化内核 R3-VAE 的公开实现 https://github.com/wwqq/R3-VAE，不是 CARE 本身） | CARE-SID：残差对齐网络 + query–document 对比损失 + anchor/重建约束 + 零初始化输出层；CARE-LR：listwise reconstruction 代理召回；量化沿用 R3-VAE 的 reference-vector rating residual quantization（hard top-1 cosine） | 检索对齐 SID 参考；尚未建候选树 |
| 24 | AST | arXiv:2611.11549v1《Not All Branches Are Equal: Adaptive Semantic ID Construction for Generative Recommendation》（RecSys '26）· `papers/24_AST.pdf` · `src/2611.11549/` · `md/24_AST.md` | **无官方仓库**（TeX/arXiv 元数据与公开检索均未见代码链接） | 自顶向下聚类的 silhouette 驱动自适应分支 `K_v`（含容量下界 `K_min`）；分支质量约束 `Σ_i π_i z_ij ≥ ρ` 的 MILP（`z_ij∈{0,1}`，`Σ_j z_ij=1`）；AST-V1/V2 变体与叶桶唯一 SID | 前缀树结构/分支不平衡参考；尚未建候选树 |

## 补充论文（#958，2026-12-09）

| # | 机制 | 论文（版本/文件） | 官方代码（URL @ commit） | 参考函数 / 公式 | 与十机制的关系 |
|---|---|---|---|---|---|
| 25 | PAT | arXiv:2612.08742v1（2026-12-05）《PAT: Popularity-Aware Tokenization for Generative Recommendation》· `papers/25_PAT.pdf` · `src/2612.08742/` · `md/25_PAT.md` | **无官方仓库**（LaTeX 源无代码链接；2026-12-09 GitHub API 检索 `"popularity-aware tokenization"`、`PAT popularity generative recommendation` 均 0 命中） | `content/method.tex`：理想目标 `\mathcal{L}_{\mathrm{pop}}=(1/L)\sum_l D_{\mathrm{KL}}(p_l\Vert u_l)`（`eq:pat-ideal-objective`，L10）；EMA 流行度估计 `E_{l,k}^{(t+1)}=\rho_tE_{l,k}^{(t)}+(1-\rho_t)\hat{E}_{l,k}^{(B_t)}`（`eq:pat-ema`，L22）；逐商品代理损失 `\hat{\mathcal{L}}_{\mathrm{pop}}`（`eq:pat-item-loss`，L36，`\operatorname{sg}[E]` 在 log 内、梯度经软分配 `q_{i,l,k}` 回传）；总目标 `\mathcal{L}_{\mathrm{tokenizer}}=\mathcal{L}_{\mathrm{base}}+\lambda\hat{\mathcal{L}}_{\mathrm{pop}}`（`eq:pat-objective`） | tokenizer 训练期 popularity-weighted token entropy 正则；未建候选树 |
| 26 | CARD / NU-RQ-VAE | arXiv:2604.26427v1（2026-04-29）《CARD: Non-Uniform Quantization of Visual Semantic Unit for Generative Recommendation》· `papers/26_CARD.pdf` · `src/2604.26427/` · `md/26_CARD.md` | https://github.com/HAI-UESTC/CARD @ `b8ce0976af253a2056b11acc05617abcd9b1f0f9`（本地 `code/CARD/`；`nu-rq-vae/`、`rqvae4/rq.py`） | `sample-sigconf.tex`：Kumaraswamy CDF/逆 `F_{\text{KS}},F_{\text{KS}}^{-1}`（`eq:kumaraswamy_cdf`，L359）与 scaled logistic/logit；可学习可逆非均匀变换 `\mathcal{T}`/`\mathcal{T}^{-1}`；`\mathcal{L}_{\text{NUQ}}=\|\mathcal{T}^{-1}(\mathcal{T}(h))-h\|_2^2`；总目标 `\mathcal{L}_{\text{overall}}=\mathcal{L}_{\text{Sem}}+\lambda_{\text{NUQ}}\mathcal{L}_{\text{NUQ}}`；NU-RQ-VAE 的 hard RQ 选码 + 重建/码本损失 | 量化前非均匀变换，plug-and-play 替换量化器；未建候选树 |
| 27 | SimCIT | arXiv:2506.16683v1（2025-06-20）《A Simple Contrastive Framework Of Item Tokenization For Generative Recommendation》· `papers/27_SimCIT.pdf` · `src/2506.16683/` · `md/27_SimCIT.md` | **无官方仓库**（LaTeX 源仅有一条与本文无关的 Wi-Fi 仓库 bib 链接；2026-12-09 GitHub API 检索 `"item tokenization" contrastive`、`SimCIT` 未见官方实现） | `SimCIT.tex`：hard 分配与残差 `c_l=\arg\min_k\|\boldsymbol{r}_l-\boldsymbol{e}_k^l\|_2^2,\ \boldsymbol{r}_{l+1}=\boldsymbol{r}_l-\boldsymbol{e}_{c_l}^l`（`eq:hard_assign`，L401）；可微软分配与重构 `\boldsymbol{r}_{l+1}=\boldsymbol{r}_l-\sum_k c_l^k\boldsymbol{e}_k^l`、`\hat{\boldsymbol{z}}=\sum_l\sum_k c_l^k\boldsymbol{e}_k^l`（`eq:soft_assign_2/3`，L447）；温度 `\tau` 的对比损失（`eq:loss`，L490）；最小充分标识目标 `\min_{\hat{\boldsymbol{z}}}I(\{\boldsymbol{z}_m\};\hat{\boldsymbol{z}})` | 纯 tokenizer：对比学习替代重建式量化；未建候选树 |
| 28 | GrIS / RQ-GAE | arXiv:2610.01533v1（2026-10-01）《Neither Black nor White: Balancing Semantic and Collaborative Signals with Graph-Informed Semantic IDs (GrIS)》· `papers/28_GrIS.pdf` · `src/2610.01533/` · `md/28_GrIS.md` | https://github.com/hirc-airecs/graph-informed-sids @ `86223e528ccdfa2502f2429c03f50961a6161026`（本地 `code/graph-informed-sids/`；论文 `main.tex` L526 声明，入库时仓库可访问）。**注**：#958 表格按入库前检索写“未见官方仓库”，实际以论文声明为准 | `main.tex`：RQ 选码/残差 L362–L365；图对比目标 `\mathcal{L}_{\mathrm{graph}}=-(1/|\mathcal{B}_+|)\sum_i\sum_j w_{ij}\log p_\theta(j\mid i,\mathcal{B})`（L388）；总损失 `\mathcal{L}=\mathcal{L}_{\mathrm{RQ}}+\beta\mathcal{L}_{\mathrm{graph}}`（L415）；DMoN 目标 `\mathcal{L}=-(1/2m)\operatorname{Tr}(S^\top BS)+(\sqrt{K}/n)\|\sum_i S_i\|_F-1`（L435–L444） | RQ-GAE 变体在 RQ-VAE 上加图感知表示与图重建；RQ-VAE 是空图特例；未建候选树 |

## 补充论文（#976，2026-12-09）

| # | 机制 | 论文（版本/文件） | 官方代码（URL @ commit） | 参考函数 / 公式 | 与十机制的关系 |
|---|---|---|---|---|---|
| 29 | PRQ-KMeans | arXiv:2608.24207v2（2026-09-03）《PRQ-KMeans: Projection Residual Quantization for Semantic ID Tokenization》· `papers/29_PRQ-KMeans.pdf` · `src/2608.24207/` · `md/29_PRQ-KMeans.md` | **无官方仓库**（LaTeX 源无代码链接；2026-12-09 GitHub 检索仅有第三方独立实现 `simonxue/PRQ-KMeans`，其 README 明确写“无官方开源”，未克隆） | `main.tex`：投影残差 `\mathbf{v}^\star=\mathbf{r}-\frac{\mathbf{r}^\top\mathbf{c}}{\lVert\mathbf{c}\rVert^2}\mathbf{c}`、逐层递归 `\mathbf{r}_i^{(\ell+1)}=\operatorname{norm}(\mathbf{r}_i^{(\ell)}-\frac{(\mathbf{r}_i^{(\ell)})^\top\mathbf{c}_i^{(\ell)}}{\lVert\mathbf{c}_i^{(\ell)}\rVert^2}\mathbf{c}_i^{(\ell)})`、carryover 保留系数 `\eta` | 只改残差量化（全局分量移除、Top-k 软质心、投影残差）；Stage-2 tokenizer 机制补充 |
| 30 | FlexCode | arXiv:2511.20673v1（2025-11-15）《Semantics Meet Signals: Dual Codebook Representation Learning for Generative Recommendation》· `papers/30_FlexCode.pdf` · `src/2511.20673/` · `md/30_FlexCode.md` | **无官方仓库**（LaTeX 源无代码链接；2026-12-09 GitHub 检索 `"Semantics Meet Signals"`、`dual codebook generative recommendation` 均 0 命中） | `acl_latex.tex`：CF/语义双码本、按流行度在固定 token 预算下分配、MoE 平衡项与对齐/平滑目标 | 只改码本分配；Stage-2 tokenizer 机制补充 |
| 31 | LAMIA | arXiv:2409.07276v3（2025-08-05）《Learning Multi-Aspect Item Palette: A Semantic Tokenization Framework for Generative Recommendation》· `papers/31_LAMIA.pdf` · `src/2409.07276/` · `md/31_LAMIA.md` | **入库时未见可用官方仓库**（论文称将开源；2026-12-09 GitHub 检索标题与 `LAMIA item palette` 均 0 命中；LaTeX 源无代码链接） | `Lamia.tex`：多面 item palette `<LaP>/<LdP>`、文本重建损失、`\mathcal{L}_\text{align}` 对比项、无训练聚类离散化 | 只改 tokenizer（并行多面嵌入）；Stage-2 tokenizer 机制补充 |
| 32 | Tlow | arXiv:2608.24176v1（2026-08-25，CIKM'26 Applied）《Tlow: Flow-based Item Tokenizer for Recommendation》· `papers/32_Tlow.pdf` · `src/2608.24176/` · `md/32_Tlow.md` | https://github.com/wjjln/Tlow @ `a4852bc12321acaa8240123f627437e255132131`（本地 `code/Tlow/`；`git rev-parse HEAD` 核验一致） | `main.tex`：可逆 flow 到标准正态隐空间、独立量化、codebook guidance 项 | 只改 tokenizer（flow + 独立量化）；Stage-2 tokenizer 机制补充 |

## 读取与校验

- 论文 Markdown：`md/NN_*.md`；公式审计：`FORMULA_AUDIT.md`（块数、平衡性、关键公式抽样）。
- 代码：`code/<name>/`，上面表格的 commit 即克隆时的 HEAD（`git -C code/<name> rev-parse HEAD` 可复验）。
- arXiv 源码：`src/<id>/`（e-print 解包），pandoc 二进制：`bin/pandoc-*/bin/pandoc`。
- Guided SID 的论文身份在 2026-12-05 复核后更正为 arXiv:2609.22227；CAT-ID2 保留为辅助参考，二者不得混用为同一机制。
