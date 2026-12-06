# Issue #743 — HypRQ-VAE / GHRQ-VAE 资料补充

## 交付
| 项 | 路径 / 值 |
|---|---|
| HypRQ-VAE PDF | `reprodce_data/papers/11_HypRQ-VAE.pdf`（arXiv:2609.03369） |
| HypRQ-VAE LaTeX | `reprodce_data/src/2609.03369/`（e-print `2609.03369.tar.gz`） |
| HypRQ-VAE Markdown | `reprodce_data/md/11_HypRQ-VAE.md`（`papers_tex/2609.03369.md`） |
| HypRQ-VAE code | `reprodce_data/code/HypRQ-VAE/` @ `1774564fe89e816e0de56efd9a495b9541a85793` |
| GHRQ-VAE PDF | `reprodce_data/papers/12_GeometryAwareHyperbolicRQVAE.pdf`（arXiv:2609.26342v2） |
| GHRQ-VAE LaTeX | `reprodce_data/src/2609.26342/`（e-print `2609.26342.tar.gz`） |
| GHRQ-VAE Markdown | `reprodce_data/md/12_GeometryAwareHyperbolicRQVAE.md`（`papers_tex/2609.26342.md`） |
| GHRQ-VAE code | `reprodce_data/code/GHRQ-VAE/` @ `58b7d1ca018d97ac7cf75febb8c10c3a4e4cc7aa` |

## 转换与校验
- 两篇 LaTeX 源码经 `reprodce_data/tex2md.py`（pandoc 3.14，LaTeX→Markdown，`--mathjax`）转换；公式逐字来自源码，未经过 OCR。
- 结构统计：HypRQ-VAE `4` display / `108` inline / `15` table rows；GHRQ-VAE `34` display / `553` inline / `0` table rows。
- 关键 token 检查：两篇均保留 `\mathcal`、`\sum`、`\oplus` 等核心符号；HypRQ 无缺失，GHRQ 无缺失。
- `check_md.py` 的旧版扫描目录为 `papers/`（该目录只有 PDF），因此本次用同一统计口径对新 `md` 文件核验并记录在上表；未修改该工具语义。
- `SOURCES.md` 已新增 #743 补充条目；`FORMULA_AUDIT.md` 已加入两篇的块数/行内公式/表格/标题记录。

## 约束
未修改模型、未启动训练、未复现代码。官方代码为浅克隆并记录精确 HEAD；GHRQ-VAE 的仓库链接来自公开检索（论文 LaTeX 正文未内嵌链接）。
