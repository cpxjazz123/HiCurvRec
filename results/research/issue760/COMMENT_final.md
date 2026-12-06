@cpxjazz123 已完成 5 篇论文与官方代码的归档，未修改模型、未启动训练。

**新增论文/Markdown**
- `papers/13_SDQ-VAE.pdf` → `md/13_SDQ-VAE.md`（`src/2612.01219/`）
- `papers/14_SimVQ.pdf` → `md/14_SimVQ.md`（`src/2411.02038/`）
- `papers/15_DIGER.pdf` → `md/15_DIGER.md`（`src/2601.19711/`）
- `papers/16_RQ-OPQ.pdf` → `md/16_RQ-OPQ.md`（`src/2509.03236/`）
- `papers/17_HyperVQ.pdf` → `md/17_HyperVQ.md`（e-print 仅 PDF；用 arXiv HTML v1 `src/2403.13015/source.html` 转换）

**官方代码（浅克隆 HEAD）**
- SDQ `7c1eff47dd398beb2061d56236104bed382adad1`
- SimVQ `d8bd94d9ca30273c8bab1b4194d8e1dc0b9d3f70`
- DIGER `263487334a2cec5f5570048b0499a3722d089841`
- onesearch-family `1fbb444bad60d0548d022089981ebc4629a1afe9`（含 `rq-opq/`）
- HyperVQ：未发现官方仓库，已在 `SOURCES.md` 如实登记「无官方仓库」

**登记与校验**
- `SOURCES.md` 增加 #760 的 13–17 行（论文版本、本地路径、URL、commit）。
- `FORMULA_AUDIT.md` 扩展到 17 篇，并记录 HyperVQ 的 HTML 转换口径。
- `check_md.py` 修正为扫描 `md/` 并补充新论文的公式 tokens；结果见 `results/research/issue760/check_md.json`：13–16 无缺失 tokens；17 无缺失 tokens（3 个展示公式 + 79 个行内公式，HTML fallback 所致）。

报告：`results/research/issue760/REPORT.md`。关闭本 Issue。
