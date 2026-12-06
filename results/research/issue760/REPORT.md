# Issue #760 — add SDQ-VAE, SimVQ, DIGER, RQ-OPQ, HyperVQ sources

## Papers

| # | Paper | PDF | LaTeX / source | Markdown | Source mode |
|---|---|---|---|---|---|
| 13 | SDQ-VAE · arXiv:2612.01219 | `reprodce_data/papers/13_SDQ-VAE.pdf` | `src/2612.01219/` | `md/13_SDQ-VAE.md` | arXiv e-print LaTeX → pandoc |
| 14 | SimVQ / SimRQ · arXiv:2411.02038 | `reprodce_data/papers/14_SimVQ.pdf` | `src/2411.02038/` | `md/14_SimVQ.md` | arXiv e-print LaTeX → pandoc |
| 15 | DIGER · arXiv:2601.19711 | `reprodce_data/papers/15_DIGER.pdf` | `src/2601.19711/` | `md/15_DIGER.md` | arXiv e-print LaTeX → pandoc |
| 16 | RQ-OPQ / OneSearch · arXiv:2509.03236 | `reprodce_data/papers/16_RQ-OPQ.pdf` | `src/2509.03236/` | `md/16_RQ-OPQ.md` | arXiv e-print LaTeX → pandoc |
| 17 | HyperVQ · arXiv:2403.13015 | `reprodce_data/papers/17_HyperVQ.pdf` | `src/2403.13015/source.html` | `md/17_HyperVQ.md` | e-print is PDF-only; arXiv HTML v1 → pandoc |

## Official code

| Repository | Local path | HEAD SHA |
|---|---|---|
| https://github.com/MTandHJ/SDQ | `reprodce_data/code/SDQ/` | `7c1eff47dd398beb2061d56236104bed382adad1` |
| https://github.com/youngsheen/SimVQ | `reprodce_data/code/SimVQ/` | `d8bd94d9ca30273c8bab1b4194d8e1dc0b9d3f70` |
| https://github.com/junchen-fu/DIGER | `reprodce_data/code/DIGER/` | `263487334a2cec5f5570048b0499a3722d089841` |
| https://github.com/benchen4395/onesearch-family | `reprodce_data/code/onesearch-family/` | `1fbb444bad60d0548d022089981ebc4629a1afe9` |
| HyperVQ | — | **no official repository found** (arXiv/OpenReview paper text and public GitHub search; recorded in `SOURCES.md`) |

`onesearch-family/rq-opq/rq_opq.py` and `rq_dynamic.py` are present. DIGER is a
large LFS checkout (about 3.4 GiB); it is ignored by repository policy and kept
in the local `reprodce_data/code/` tree.

## Registration and validation

- `reprodce_data/SOURCES.md` adds rows 13–17 with paper, local paths, code URLs
  and exact HEAD SHAs (HyperVQ: no official repository).
- `reprodce_data/FORMULA_AUDIT.md` now covers 17 papers and records the
  HTML fallback for HyperVQ.
- `reprodce_data/check_md.py` now reads `md/` (the previous `papers/` path
  scanned PDFs only) and includes the new expected formula tokens.
- `reprodce_data/check_md.py` output: `results/research/issue760/check_md.json`.
  New papers 13–16 have 13–25 display formulas and no missing key tokens;
  HyperVQ has 3 display formulas plus 79 inline formulas and no missing key
  tokens. HyperVQ's lower display count is a consequence of using the arXiv HTML
  rather than absent LaTeX source.

No model code, training, or Stage2/Stage3 was run or modified.
