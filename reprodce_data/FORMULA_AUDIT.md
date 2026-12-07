# 二十四篇论文 Markdown 公式审计（2026-12-08）

转换口径：
- 15 篇有 arXiv LaTeX 源码（LETTER、CoST、QuaSID、CAT-ID2/Guided、DRQ、R3-VAE、GRIT、Rotation Trick、QINCo、HypRQ、GHRQ、SDQ、SimVQ、DIGER、RQ-OPQ）：
  直接用源码经 pandoc 转 Markdown，公式为源文件逐字 LaTeX（仅去 \begin{equation} 包装、\bm→\boldsymbol、
  align→aligned、去 \label/\tag），不经过 OCR，因此与论文公式一致。
- 1 篇无 arXiv 源码（HG-Rec, PMLR v306）：docling 从 PDF 提取后，逐条按 PDF 原文人工重写 24 个公式块（式 1–22），
  并修复被混入公式的正文（Möbius 加、tanh/arctanh 说明、损失函数、体积元、codebook 增长等）。
- #760 新增 13–16 篇有 arXiv LaTeX 源码，用 `tex2md.py` 转 Markdown；17 HyperVQ 的 e-print 仅有 PDF，
  使用 arXiv HTML v1（`src/2403.13015/source.html`）经 pandoc 转 Markdown，公式为 MathML 转换结果而非逐字 LaTeX。
- #789 新增 18–21 篇（AdaSID、MME-SID、HiD-VAE、DiscRec）均有 arXiv LaTeX 源码，用 `tex2md.py` 转 Markdown，
  公式为源码逐字 LaTeX；`check_md.py` 已加入四篇的关键公式 token 检查。
- #841 新增 22–24 篇（ReSID、CARE、AST）均有 arXiv LaTeX 源码，用 `tex2md.py` 转 Markdown；
  ReSID 另克隆官方仓库 `code/ReSID@45c1c6a2…`。AST 的公式以行内为主（1 个展示块 + 142 个行内公式），
  `check_md.py` 把它列为 `INLINE_HEAVY`，不按展示块数量判失败。

| 文件 | 展示公式块 | 行内公式 | 表格行 | 标题 | 关键公式抽样 |
|---|---|---|---|---|---|
| 01_LETTER.md | 13 | 170 | 0 | 22 | OK |
| 02_CoST.md | 4 | 88 | 21 | 11 | OK |
| 03_QuaSID.md | 16 | 225 | 14 | 38 | OK |
| 04_HG-Rec.md | 24 | 26 | 102 | 51 | OK |
| 05_GuidedSID_CAT-ID2.md | 7 | 133 | 42 | 18 | OK |
| 06_DRQ.md | 13 | 116 | 0 | 21 | OK（overlap 核、O_π、K_eff 均在；CL 式 `L = E[...] + λL_contrastive` 与 InfoNCE 段完整） |
| 07_R3-VAE.md | 11 | 165 | 0 | 49 | OK |
| 08_GRIT-VQ.md | 42 | 900 | 11 | 133 | OK |
| 09_RotationTrick.md | 56 | 719 | 32 | 38 | OK |
| 10_QINCo.md | 4 | 279 | 14 | 27 | OK |
| 11_HypRQ-VAE.md | 4 | 108 | 15 | 14 | OK（双曲 ID / RQ 公式在行内） |
| 12_GeometryAwareHyperbolicRQVAE.md | 34 | 553 | 0 | 29 | OK（Möbius/d-HSTE 公式齐） |
| 13_SDQ-VAE.md | 25 | 413 | 37 | 25 | OK（结构扩散/SDQ 损失） |
| 14_SimVQ.md | 16 | 184 | 0 | 30 | OK（SimVQ 线性码本变换） |
| 15_DIGER.md | 20 | 166 | 37 | 16 | OK（可微 SID） |
| 16_RQ-OPQ.md | 13 | 120 | 27 | 23 | OK（RQ-OPQ） |
| 17_HyperVQ.md | 3 | 79 | 5 | 21 | OK（HTML 转换；Poincaré/MLR 公式在展示与行内） |
| 18_AdaSID.md | 14 | 101 | 25 | 26 | OK（自适应重叠/碰撞项；`L_col^ada`、`L_cf` 在） |
| 19_MME-SID.md | 11 | 153 | 0 | 33 | OK（MM-RQ-VAE/SID；RQ 公式在） |
| 20_HiD-VAE.md | 11 | 167 | 6 | 29 | OK（层级 tag、uniqueness loss；公式在） |
| 21_DiscRec.md | 19 | 146 | 0 | 34 | OK（解耦 tokenizer/推荐目标；公式在） |
| 22_ReSID.md | 26 | 245 | 0 | 43 | OK（GAOQ 目标/正交匹配、FAMAE 掩码重建；Hungarian 与 `\mathbf` 在） |
| 23_CARE.md | 11 | 184 | 18 | 24 | OK（CARE-SID 对比/锚定、CARE-LR listwise；`\mathcal{L}`、`\lambda` 在） |
| 24_AST.md | 1 | 142 | 10 | 23 | OK（silhouette 自适应分支、MILP 质量约束；`\mathrm{Sil}`、`\mathcal{I}`、MILP 在；行内为主） |

平衡性检查：所有文件的 `$` 总数为偶数；展示公式块的 `{}` 与 `\left/\right` 配平；
无残留 `\begin{equation}/align`、`\label`。HG-Rec 的 24 个块与 PDF 式 (1)–(22) 一一对应；22–24 篇的块数与行内数见上表。
