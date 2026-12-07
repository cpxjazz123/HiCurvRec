# Issue #857 RUN_LOG — PAPER_PACKAGE_V23 (no training)

- INFRA_MODE FROZEN; no training; read-only over the frozen issues 828/836/840/844/848/849/853/855.
- `build_package.py`: MAIN_TABLES.json/md from each issue's STAGE3_ANALYSIS (candidate/references/
  paired), stage2_metrics and test_final; FORMULA_AND_REFUTATIONS.md from the issue855 reference
  implementation + per-tree calibrations + the five HYPOTHESES.json; REPRODUCIBILITY_MANIFEST.json
  with existence checks of target/SID/test_final/Stage4 audit/R2 ledger paths.
- BUILD.log records the command and exit.

## Results

See MAIN_TABLES.md/json, FORMULA_AND_REFUTATIONS.md (with FORMULA_PARAMS.json) and
REPRODUCIBILITY_MANIFEST.json; all referenced paths exist at the recorded HEAD.
