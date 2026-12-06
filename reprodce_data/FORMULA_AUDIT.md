# 十二篇论文 Markdown 公式审计（2026-12-06）

转换口径：
- 9 篇有 arXiv LaTeX 源码（LETTER、CoST、QuaSID、CAT-ID2/Guided、DRQ、R3-VAE、GRIT、Rotation Trick、QINCo）：
  直接用源码经 pandoc 转 Markdown，公式为源文件逐字 LaTeX（仅去 \begin{equation} 包装、\bm→\boldsymbol、
  align→aligned、去 \label/\tag），不经过 OCR，因此与论文公式一致。
- 1 篇无 arXiv 源码（HG-Rec, PMLR v306）：docling 从 PDF 提取后，逐条按 PDF 原文人工重写 24 个公式块（式 1–22），
  并修复被混入公式的正文（Möbius 加、tanh/arctanh 说明、损失函数、体积元、codebook 增长等）。

| 文件 | 展示公式块 | 行内公式 | 表格行 | 标题 | 关键公式抽样 |
|---|---|---|---|---|---|
| 01_LETTER.md | 13 | 170 | 0 | 22 | OK |
| 02_CoST.md | 4 | 88 | 21 | 11 | OK |
| 03_QuaSID.md | 16 | 225 | 14 | 38 | OK |
| 04_HG-Rec.md | 24 | 26 | 102 | 51 | OK |
| 05_GuidedSID_CAT-ID2.md | 7 | 133 | 42 | 18 | OK |
| 06_DRQ.md | 13 | 116 | 0 | 21 | OK（overlap 核、O_π、K_eff 均在） |
| 07_R3-VAE.md | 11 | 165 | 0 | 49 | OK |
| 08_GRIT-VQ.md | 42 | 900 | 11 | 133 | OK |
| 09_RotationTrick.md | 56 | 719 | 32 | 38 | OK |
| 10_QINCo.md | 4 | 279 | 14 | 27 | OK |
| 11_HypRQ-VAE.md | 4 | 108 | 15 | 14 | OK（双曲 ID / RQ 公式在行内） |
| 12_GeometryAwareHyperbolicRQVAE.md | 34 | 553 | 0 | 29 | OK（Möbius/d-HSTE 公式齐） |

平衡性检查：所有文件的 `$` 总数为偶数；展示公式块的 `{}` 与 `\left/\right` 配平；
无残留 `\begin{equation}/align`、`\label`。HG-Rec 的 24 个块与 PDF 式 (1)–(22) 一一对应。
