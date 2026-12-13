# Issue #1163 verdict

**AUDIT_FIXES_COMPLETE / NO TRAINING.**

- F1: both real logs are tracked; hashes are recomputed.
- F2: true `lambda2=0.0`, `lambda_second_largest=2.0`, components=235,
  largest=1,456; heat upper-bound gate added.
- F3: host-graph test is skipif-guarded.
- F4: plain `get_indices` rejection test exists; REPORT is consistent.
- Tests: **81 passed** (v61) and **14 passed** (Stage2 identity).
- No target `.npz` rebuild; SHA remains `7d10e4b7...`; `model/*.py` 4/4.
- No Stage2/SID/Stage3/Stage4/R2 training, evaluation, rerank, or tuning was run.
