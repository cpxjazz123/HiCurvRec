# Issue #1175 check

| gap | repair | evidence |
|---|---|---|
| T_kappa vs T63 values | `1,580` and `72` / `0.06066315648260001` recorded | `REAL_GRAPH_PREFLIGHT.json`, test |
| log/blob SHA conflict | both logs `11 passed`, SHA `0409e4ff...` | `pytest_v63.txt`, `TOOL_CHAINS.json` |
| Stage3 nested path | `stage3_artifacts.final_test` -> `results/research/issue1170/test_final.json` | `TOOL_CHAINS.json` |
| spectral overflow negative test | `pytest.raises` at forced `lamk=2.5` | `tests/test_v63_operator.py` |
| training | none | scope boundary |

Test: `11 passed in 6.15s`, exit 0.
