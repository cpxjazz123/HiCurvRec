# Issue #1154 run log

- 2026-12-13: #1153 closed INVALID_PREFIX_FREEZE__NEGATIVE_FULL; the root cause was the generic checkpoint exporter.
- INFRA_MODE=BUILD recorded under the issue's explicit “修复 Stage 2 导出路径” sentence.
- Added tree-owned `v60_export.py` adapter, framework hook in
  `tools/stage2_identity/export_check.py`, trainer fail-fast assertion and
  `STAGE2_MANIFEST.json/.sha256`.
- Set single-card `BATCH_SIZE_PER_RANK=1024`, `GLOBAL_BATCH_SIZE=4096`,
  `accumulation_steps(1)=4`; optimizer step due on micro-batch 4 / last window.
- Added pure-query half-split analyzer and baseline preregistration.
- Tests: candidate 26 passed; v60f 7 passed; Stage2 identity 13 passed.
- Tests: candidate 25 passed; v60f 7 passed; Stage2 identity 13 passed.
- Real export probe: adapter `same_l1=1.0`, no rewrite; generic path 1,057 L1
  mismatches and is rejected.
- Offline precheck: PASS (`l1_equal=true`, non-absorbable 0.808780).
- No Stage2/SID/Stage3/Stage4/R2 training was run.
