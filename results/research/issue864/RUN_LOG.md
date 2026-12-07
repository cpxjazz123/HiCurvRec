# Issue #864 RUN_LOG — appendix bundle (no training)

- INFRA_MODE FROZEN; no training; no candidate/model/tools/Stage3/assets edits; no changes to the
  frozen issue855..863 files.
- `build_bundle.py`: embeds the issue858 formula/main/Stage2 tables and the issue863 complete
  refutations verbatim into a standalone article with prose derived from PAPER_SECTION_DRAFT and
  numbers from MAIN_TABLES/VERIFY.
- `test_appendix_bundle.py`: label/ref pairing, brace/environment/math checks, verbatim source
  comparison, and a two-pass pdflatex compile.

## Results

- COMPILE.log: PASS1=0, PASS2=0, 4 pages, 301,969 bytes; no undefined references.
- PYTEST.log: 4 passed (including the compile check).
