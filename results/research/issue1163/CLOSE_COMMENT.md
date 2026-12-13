Issue #1163 audit fixes complete without training.

- F1: both real test logs are tracked (`81 passed` / `14 passed`) and
  `MODULE_CHECKS`/`source_hashes` are recomputed.
- F2: `lambda2=0.0` is the true second-smallest eigenvalue; the former value
  is recorded as `lambda_second_largest=2.0`; components=235,
  largest_component=1,456; heat `lambda_max(L(kappa)) <= lambda_max(L(0))+1e-10`
  is enforced and tested.
- F3: host-graph tests are `skipif`-guarded.
- F4: plain `get_indices` export rejection is tested; `REPORT.md` is consistent.
- Target `.npz` SHA remains `7d10e4b7...`; no rebuild; `model/*.py` 4/4.
- No Stage2/SID/Stage3/Stage4/R2 training, evaluation, rerank, or tuning was run.
