# Issue #889 REPORT — reproducible environment spec (no training)

## 1. Method

`build_env_spec.py` re-runs the issue888 self-test, re-hashes the invariants, then performs a
read-only AST/import scan over three scopes:

- **training**: 104 `.py` files of the five K_geo v23 motif trees;
- **test_scripts**: 28 `test_*.py` files under issue855..888;
- **reproduction_scripts**: 42 other `.py` files under issue855..888.

It also parses every `.tex` under issue855..888, queries installed package versions, records the
Python/pytest/pdfLaTeX/git versions, snapshots issue855..888 before/after, and writes
`ENV_REPRO_SPEC_V23.json` plus `REPRO_PLAYBOOK_V23.md`.

## 2. Result

**env_spec_ready = true**; issue888 self-test 4 passed; invariants unchanged (PDF `4c129a50…`,
422-file digest `6bc8d285…`, archive `84a39626…`).

- third-party by scope — training: numpy, pandas, pytest, scipy, sklearn, torch; test scripts:
  pytest, yaml; reproduction scripts: matplotlib, numpy, pyarrow, scipy, sklearn, torch;
- versions recorded: numpy 1.26.4, scipy 1.11.4, scikit-learn 1.2.2, pandas 2.1.4, matplotlib 3.8.0,
  pyarrow 14.0.2, pytest 7.4.0, PyYAML 6.0.1; torch is declared by the training/reproduction code but
  not installed in the read-only verification interpreter (training uses the project interpreters);
- CLI: Python 3.11.7, pytest 7.4.0, pdfTeX 3.14159265-2.6-1.40.21 (TeX Live 2020), git 2.52.0;
- LaTeX: the repository has no root `papers/` directory; the 12 actual `.tex` sources under
  issue855..888 use amsmath, amssymb, booktabs, fontenc, geometry, graphicx;
- issue855..888 snapshot: 576 files, zero changed paths.

## 3. Verification

`test_env_repro_spec.py`: **5 passed** — the recorded self-test plus a fresh issue888 run, exact AST
import manifests vs the spec, dependency-set re-derivation, package/CLI versions, LaTeX package
re-scan, clean text scan and the invariants/tamper checks.
