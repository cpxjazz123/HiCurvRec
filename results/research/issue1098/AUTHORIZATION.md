# Issue #1098 authorization gate

Status: **AWAITING_OWNER_AUTHORIZATION**

Issue #1098 is the second-stage execution authorization request.  It explicitly
states that recip already has five edge-weight mechanism versions, exceeding the
"同一 pilot 最多 3 个机制版本" limit, and that **no training may start until the
owner explicitly checks the approval box**.

## Checked

- `fdc1fc7b60` v39 fixes are present; #1097 closed with 79 tests passed.
- Candidate tree: `stage2_RQ-VAE/TIGER_2018_graphrecip_v39_nodepot_rq`.
- `model/*.py` 4/4; frozen target/calibration/graph unchanged.
- Issue #1098 body: approval box `[ ] 放宽 3 版本上限，批准 v39 实跑` is **unchecked**.
- Issue comments: none.
- No Stage2/Stage3 process started for #1098.

## Decision

Do **not** start Stage2/Stage3.  Keep #1098 OPEN pending owner authorization.
If the owner approves, the next step is exactly the locked single-card 1000-
epoch Stage2 and count-only 150-epoch Stage3 protocol; no parameter changes.
