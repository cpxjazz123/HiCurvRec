# REPRO_PLAYBOOK_V23 — read-only reproduction environment

Repo SHA `e3f1e3786f9200cf5ba7089f6bd3a897fbdb7102` · generated 2026-12-07T20:42:04.066518+00:00

## 1. Quick read-only verification

```bash
python3 -m pytest -q results/research/issue888/test_badge_evaluation.py   # 4 passed
python3 results/research/issue886/final_closure.py                        # 19 suites, 75/75
python3 -m pytest -q results/research/issue889/test_env_repro_spec.py     # this spec
```

## 2. Interpreter

- verification: Python 3.11.7 with pytest and PyYAML;
- training (not needed for read-only checks): `genrec_env` (Python 3.10) or `genrec_env_v2` (Python 3.9), as recorded in the project rules.

## 3. Dependencies by scope

| scope | third-party imports |
|---|---|
| training | `numpy`, `pandas`, `pytest`, `scipy`, `sklearn`, `torch` |
| test_scripts | `pytest`, `yaml` |
| reproduction_scripts | `matplotlib`, `numpy`, `pyarrow`, `scipy`, `sklearn`, `torch` |

| module | distribution | version | installed |
|---|---|---|---|
| `matplotlib` | matplotlib | 3.8.0 | True |
| `numpy` | numpy | 1.26.4 | True |
| `pandas` | pandas | 2.1.4 | True |
| `pyarrow` | pyarrow | 14.0.2 | True |
| `pytest` | pytest | 7.4.0 | True |
| `scipy` | scipy | 1.11.4 | True |
| `sklearn` | scikit-learn | 1.2.2 | True |
| `torch` | torch | not installed | False |
| `yaml` | PyYAML | 6.0.1 | True |

## 4. CLI tools

- python: 3.11.7
- pytest: pytest 7.4.0
- pdflatex: pdfTeX 3.14159265-2.6-1.40.21 (TeX Live 2020)
- git: git version 2.52.0

## 5. LaTeX sources

- `papers/` root present: False (the repository keeps the paper sources under `results/research/issue855..888`);
- scanned .tex files: 12; document classes: `article`;
- packages: `amsmath`, `amssymb`, `booktabs`, `fontenc`, `geometry`, `graphicx`.

## 6. Integrity

- issue888 self-test: True (exit 0);
- invariants: PDF `4c129a50779fcd4d764d42d130b8aa2e156c7cb3f89d2d0c8badbc104b9cc8d3`, 422-file digest `6bc8d2852f65143a5c73780d497c52671d2ec57a217cc8b633ad100f80159543`, archive `84a396265cabcc5ae82b09ba54d25fa57a747eb5935028451ca933c9ea294f91`, match = true;
- issue855..888 snapshot: 576 files, changed = [].
