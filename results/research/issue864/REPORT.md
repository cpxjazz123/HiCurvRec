# Issue #864 REPORT — compilable appendix bundle

## 1. Inputs

issue859 PAPER_SECTION_DRAFT.md (prose), issue858 LATEX_MAIN_TABLE.tex / LATEX_STAGE2_DIAGNOSTICS.tex /
LATEX_FORMULA_BLOCK.tex, and issue863 LATEX_COMPLETE_REFUTATIONS.tex; all read-only.

## 2. Output

APPENDIX_BUNDLE_V23.tex: one standalone article with a full preamble, the five prose sections, and
the four tables embedded verbatim; every table and section is labelled and referenced. The numbers in
the prose come from issue857 MAIN_TABLES.json and issue855 VERIFY_V23.json.

## 3. Verification

- pdflatex (TeX Live 2020): two passes, exit 0, 4 pages, 301,969 bytes, zero undefined references.
- test_appendix_bundle.py: 4 passed (labels/refs, balanced syntax, verbatim inclusion, compile).

## 4. Verdict

The paper appendix compiles standalone and every embedded table is byte-identical to its frozen
source; the bundle is ready to drop into the manuscript.
