# Issue #976 — 第三批论文入库（PRQ-KMeans / FlexCode / LAMIA / Tlow）

日期：2026-12-09。范围：arXiv e-print 下载、PDF、pandoc Markdown、SOURCES/FORMULA_AUDIT 登记、Tlow 代码只读浅克隆。**未建 ARM 树、未改 Stage2 代码、未启动任何训练。**

## 1. 四篇论文与产物

| # | 机制 | arXiv | PDF | Markdown | 源文件数 | 展示公式（逐块一致） |
|---|---|---|---|---|---|---|
| 29 | PRQ-KMeans | 2608.24207v2 | `reprodce_data/papers/29_PRQ-KMeans.pdf` | `reprodce_data/md/29_PRQ-KMeans.md` | 15 | 5/23（宏展开差异，见 §2） |
| 30 | FlexCode | 2511.20673v1 | `reprodce_data/papers/30_FlexCode.pdf` | `reprodce_data/md/30_FlexCode.md` | 20 | 7/7 |
| 31 | LAMIA | 2409.07276v3 | `reprodce_data/papers/31_LAMIA.pdf` | `reprodce_data/md/31_LAMIA.md` | 77 | 7/13（自定义宏，见 §2） |
| 32 | Tlow | 2608.24176v1 | `reprodce_data/papers/32_Tlow.pdf` | `reprodce_data/md/32_Tlow.md` | 14 | 18/18 |

SHA-256（完整见 `VERIFY.json`）：

| # | PDF | Markdown | e-print |
|---|---|---|---|
| 29 | `17fdad69b2cf…` | `64cb5fc81693…` | `19606142ad72…` |
| 30 | `b3573a8004f8…` | `5c2e0db6aa83…` | `2db8452eab0d…` |
| 31 | `b71452cc223f…` | `d18dc4059e19…` | `e1239e75fe1b…` |
| 32 | `80f64512270d…` | `79f8fdb34cc9…` | `7322cf61e19e…` |

## 2. 转换与公式核对

- 工具：`reprodce_data/bin/pandoc-3.14/bin/pandoc`；复用 `tex2md.fix_math`。
- LAMIA 的 `Lamia.tex` 有 `% \begin{figure}` 后跟未注释的 `\end{figure}`，pandoc 直接把 `\end{figure}` 当成文档结束而失败。`issue976/convert_batch.py` 在**展开副本**中把这类无配对的 `\end` 注释掉（源文件不动），随后转换成功。
- 逐块审计：`verify_formulas.py` 对每个展示环境按 `fix_math` 同口径规范化后做逐字包含检查（`FORMULA_CHECK.json`）。
  - 30 FlexCode 7/7、32 Tlow 18/18 逐字一致。
  - 29 PRQ-KMeans：源用 `\normalize/\vr/\vc` 等自定义宏，pandoc 展开为 `\operatorname{norm}\!\left(...\right)`；5/23 逐字命中，其余为宏展开/空格差异。人工抽查 3 个核心公式均在 md 中：投影残差 `v*=r-(r^Tc/||c||²)c`、逐层递归、carryover 保留系数 `η`。
  - 31 LAMIA：`\mathdto/\palette` 等自定义宏导致 7/13 逐字命中；人工抽查多面 palette 定义 `<LaP>/<LdP>`、文本重建目标、`\mathcal{L}_\text{align}` 对比项均在 md 中。
- `check_md.py` 已加入 29–32 的关键 token；四篇 `missing_key_tokens=[]`。旧文件中的既有 suspect 列表与本次新增无关。

## 3. 代码核对（只读）

| 机制 | 结论 | 证据 |
|---|---|---|
| Tlow | 官方仓库浅克隆 | `code/Tlow/` @ `a4852bc12321acaa8240123f627437e255132131`（`git rev-parse HEAD` 一致） |
| PRQ-KMeans | 无官方仓库 | LaTeX 源无代码链接；2026-12-09 GitHub 仅有第三方独立实现 `simonxue/PRQ-KMeans`，README 明确写“无官方开源”，未克隆 |
| FlexCode | 无官方仓库 | LaTeX 源无链接；`"Semantics Meet Signals"`、`dual codebook generative recommendation` 均 0 命中 |
| LAMIA | 入库时未见可用官方仓库 | 论文称将开源；标题与 `LAMIA item palette` 检索 0 命中；LaTeX 源无链接 |

## 4. 登记

- `reprodce_data/SOURCES.md`：新增「补充论文（#976，2026-12-09）」段，行 29–32；1–28 未改动。
- `reprodce_data/FORMULA_AUDIT.md`：标题更新为三十二篇；新增 29–32 的块数/行内/表格/标题行与宏展开说明。
- `reprodce_data/check_md.py`：新增 29–32 的期望 token。

## 5. 复现命令

```bash
python3 results/research/issue976/convert_batch.py
python3 results/research/issue976/verify_formulas.py
python3 reprodce_data/check_md.py > results/research/issue976/CHECK_MD.log
python3 results/research/issue976/record_verify.py
```

## 6. 约束遵守

未创建 `stage2_RQ-VAE/reproduce/*` 新树，未修改 Stage2/Stage3 源码，未运行 `stage2_start`/`stage3_start` 或任何训练。
