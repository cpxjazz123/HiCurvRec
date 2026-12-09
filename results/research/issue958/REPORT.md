# Issue #958 — 新批次论文入库（PAT / CARD-NU-RQ-VAE / SimCIT / GrIS-RQ-GAE）

日期：2026-12-09。范围：arXiv e-print 下载、PDF、pandoc Markdown、SOURCES/FORMULA_AUDIT
登记、CARD 代码只读浅克隆。**未建 ARM 树、未改 Stage2 代码、未启动任何训练。**

## 1. 四篇论文与产物

| # | 机制 | arXiv | PDF | Markdown | 源文件数 | 公式块（逐块一致） |
|---|---|---|---|---|---|---|
| 25 | PAT | 2612.08742v1 | `reprodce_data/papers/25_PAT.pdf` | `reprodce_data/md/25_PAT.md` | 23 | 16/16 |
| 26 | CARD / NU-RQ-VAE | 2604.26427v1 | `reprodce_data/papers/26_CARD.pdf` | `reprodce_data/md/26_CARD.md` | 16 | 12/12 |
| 27 | SimCIT | 2506.16683v1 | `reprodce_data/papers/27_SimCIT.pdf` | `reprodce_data/md/27_SimCIT.md` | 13 | 11/11（6 个整块注释环境不计） |
| 28 | GrIS / RQ-GAE | 2610.01533v1 | `reprodce_data/papers/28_GrIS.pdf` | `reprodce_data/md/28_GrIS.md` | 5 | 10/10 |

SHA-256（完整记录见 `VERIFY.json`）：

| # | PDF SHA-256 | Markdown SHA-256 | e-print SHA-256 |
|---|---|---|---|
| 25 | `1c6eef7fec05…` | `736dc40a9518…` | `f896ae4b5a2f…` |
| 26 | `21c6ab7398ad…` | `2584df28617f…` | `bfd43a6d36d0…` |
| 27 | `bc00cea28d65…` | `f55f0fe6d2d0…` | `9bb828d30b59…` |
| 28 | `2031c5714af5…` | `918f33d1fc3b…` | `1df16246ba19…` |

`src/<id>/` 目录树哈希（逐文件 sha256 归并）同样在 `VERIFY.json`；`src/`、`code/` 按
`.gitignore` 不入库，PDF/Markdown/papers_tex 入库。

## 2. 转换与公式核对

- 工具：`reprodce_data/bin/pandoc-3.14/bin/pandoc`，复用 `reprodce_data/tex2md.py` 的
  `fix_math` 规范化（`\bm→\boldsymbol`、去 `\label/\tag`、align/gather→aligned）。
- PAT 的 `content/main_content.tex` 在二级嵌套里使用根相对 `\input{content/...}`，标准
  `tex2md.expand` 只按包括文件目录解析会漏掉正文。`results/research/issue958/convert_batch.py`
  为此同时按「包括文件目录 + 主 tex 根」解析；修复前 PAT md 仅 12 KB（只有附录），修复后
  63 KB（Introduction→Conclusion→附录完整）。
- 逐块审计：`results/research/issue958/verify_formulas.py` 将每个展示公式环境按
  `fix_math` 同口径规范化后在 md 中做逐字包含检查，结果 `FORMULA_CHECK.json`。
  - CARD 源 12 个环境全部命中；其中 `eq:logit_scaled` 与相邻公式在 md 合并为同一 `$$` 块，
    故 md 展示块计 11。
  - SimCIT 源 17 个环境中 6 个是整块注释（`%`），不计入；其余 11 个有效块全部命中。
  - GrIS 的 `\argmin` 由 `\DeclareMathOperator*{\argmin}{arg\,min}`（`main.tex` L61）定义，
    pandoc 输出 `\mathop{\mathrm{arg\,min}}`，属宏展开，不是偏差。
- `check_md.py` 已加入 25–28 的关键 token；运行结果 `CHECK_MD.log` / `check_md.json`，
  四篇 `missing_key_tokens=[]`。

## 3. 代码核对（只读）

| 机制 | 结论 | 证据 |
|---|---|---|
| CARD | 官方仓库浅克隆 | `code/CARD/` @ `b8ce0976af253a2056b11acc05617abcd9b1f0f9`（`git rev-parse HEAD` 核验一致；`nu-rq-vae/`、`rqvae4/rq.py`） |
| GrIS | **论文声明了官方仓库，已克隆** | `main.tex` L526 `https://github.com/hirc-airecs/graph-informed-sids`；`code/graph-informed-sids/` @ `86223e528ccdfa2502f2429c03f50961a6161026`。Issue 表格的「未见官方仓库」按入库前检索填写，以论文声明为准（`VERIFY.json::searches.issue_table_corrections`） |
| PAT | 未见官方仓库 | LaTeX 源无代码链接；2026-12-09 GitHub REST `search/repositories`：`"popularity-aware tokenization"`=0、`PAT popularity generative recommendation`=0 |
| SimCIT | 未见官方仓库 | LaTeX 源唯一 GitHub 链接是无关的 Wi-Fi bib 条目；`"item tokenization" contrastive`=0；`SimCIT` 命中 738 个同名无关项目（SimCity 等） |

## 4. 登记

- `reprodce_data/SOURCES.md`：新增「补充论文（#958，2026-12-09）」段，行 25–28；
  1–24 行未改动。四篇的 md/pdf/src 路径均已核验存在（模板占位符 `md/NN_*.md`、`src/<id>/`
  除外）。
- `reprodce_data/FORMULA_AUDIT.md`：标题更新为二十八篇，新增 25–28 的块数/行内/表格/标题
  行与逐块核对说明。
- `reprodce_data/check_md.py`：新增 25–28 的期望 token。

## 5. 复现命令

```bash
python3 results/research/issue958/convert_batch.py
python3 results/research/issue958/verify_formulas.py
python3 reprodce_data/check_md.py > results/research/issue958/CHECK_MD.log
python3 results/research/issue958/record_verify.py
```

## 6. 约束遵守

未创建 `stage2_RQ-VAE/reproduce/*` 新树，未修改 Stage2/Stage3 源码，未运行
`stage2_start`/`stage3_start` 或任何训练步骤。
