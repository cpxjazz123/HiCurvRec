# Issue #1175 verdict

**REPAIR COMPLETE; NO TRAINING.**

- `REAL_GRAPH_PREFLIGHT.json` now separates `T_kappa` (`1,580` moved rows) from
  final `T63` (`72` moved rows, `rel_norm=0.06066315648260001`), matching the
  hypothesis and the pinned test.
- `logs/pytest_v63.log` and `pytest_v63.txt` are the same `11 passed` blob with
  SHA `0409e4ff...`; `MODULE_CHECKS.json`, `source_hashes.txt` and
  `TOOL_CHAINS.json` are recomputed against it.
- `stage3_artifacts.final_test` now points to
  `results/research/issue1170/test_final.json`, SHA `0c03e3ab...`.
- A spectral-overflow negative test forces `lamk=2.5` and asserts the operator
  raises on the certified bound.

No Stage2/SID/Stage3/Stage4/R2, training, rerun, tuning, rerank or postprocess
was run. v62 remains frozen; this verdict authorizes no v63 run.
