# 十机制复现资料（论文 + 公开代码）

下载时间：2026-12-05。路径按要求为 `reprodce_data/`。

| # | 机制 | 论文 | 公开代码 |
|---|---|---|---|
| 1 | LETTER | Learnable Item Tokenization for Generative Recommendation (CIKM'24), arXiv:2405.07314 | https://github.com/HonghuiBao2000/LETTER |
| 2 | CoST | CoST: Contrastive Quantization based Semantic Tokenization for Generative Recommendation (RecSys'24), arXiv:2404.14774 | 未找到官方仓库 |
| 3 | QuaSID | Stop Treating Collisions Equally: Qualification-Aware Semantic ID Learning (arXiv:2603.00632) | 未找到官方仓库 |
| 4 | HG-Rec | Hyperbolic RQ-VAE enhanced Generative Recommendation with Differential-Length Codebook Strategy (ICML'26, PMLR v306 zhang26ht) | 未找到官方仓库 |
| 5 | Guided SID | Guiding the coarse levels of semantic IDs makes the fine levels learnable (arXiv:2609.22227) | 无官方仓库；CAT-ID2（arXiv:2511.01461，https://github.com/lxbdtt/CAT-ID2）仅作类别树辅助参考 |
| 6 | DRQ | Decoupled Residual Quantization for Robust Semantic IDs (arXiv:2606.01844) | 未找到官方仓库 |
| 7 | R3-VAE | R3-VAE: Reference Vector-Guided Rating Residual Quantization VAE (arXiv:2604.11440) | 未找到官方仓库 |
| 8 | GRIT-VQ | Generalized Radius and Integrated Codebook Transforms for Differentiable VQ (CPAL'26, arXiv:2602.01140) | 未找到官方仓库 |
| 9 | Rotation Trick | Restructuring Vector Quantization with the Rotation Trick (arXiv:2410.06424) | https://github.com/cfifty/rotation_trick |
| 10 | QINCo | QINCo: Residual Quantization with Implicit Neural Codebooks (ICML'24, arXiv:2401.14732) | https://github.com/facebookresearch/Qinco |

- `papers/`：主论文 PDF（01–10；04 为 PMLR 官方 PDF；05 另含 CAT-ID2 辅助参考 PDF）。
- `papers/05_GuidedSID_2609.22227.pdf` 与 `md/05_GuidedSID.md` 是第 5 组的正式论文口径。
- `code/`：4 个公开仓库（LETTER、CAT-ID2、rotation_trick、Qinco），均为 `--depth 1` 克隆。
- 对应本仓库的实现树：`stage2_RQ-VAE/reproduce/TIGER_2018_{letter5,cost3,quasid2,hgrec3,guided,drqk,r3,grit3,rot2,qinco3}_rq/`。

## Markdown 转换（2026-12-05）

- `md/`：10 篇论文的 Markdown。9 篇由 arXiv LaTeX 源码经 pandoc 直接转换（公式为源文件 LaTeX，非 OCR）；
  `04_HG-Rec.md` 无 arXiv 源码，由 docling 提取后按 PDF 原文人工重写全部 24 个公式块（式 1–22）。
- `papers_tex/`：9 篇的 pandoc 原始转换结果（按 arXiv id 命名）。
- `src/`：arXiv LaTeX 源码（e-print），`bin/`：pandoc 3.14 静态二进制。
- `tex2md.py`、`fix_hgrec_math.py`、`convert_noocr.py`：转换与修公式脚本。
- `FORMULA_AUDIT.md`：逐文件公式审计（块数、行内公式、平衡性、关键公式抽样）。
- `SOURCES.md`：每组论文版本、官方代码 commit、参考函数/公式与复现目标对应关系。

机制验收证据在 `results/research/issue354/mechanism_evidence/`（每组每版本一份），schema 与状态语义见该目录 README；`audit_ten.py` 只把证据齐全且指标过线的版本标为 `REPRO_PASS`。
