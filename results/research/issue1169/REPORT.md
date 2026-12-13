# Issue #1169 report - zero-flow target-to-four-code export test

## D4 repair

The previous zero-flow test could pass without carrying the actual zero-flow
target through the export path: it handed a fixed Phase-1 three-column table to
`extend_anchor_collisions`, whose zero-flow fast path returns Phase 1 directly.

The repaired test now:

1. builds `T_v62` for each of `eta=0`, all `kappa=0`, and all `kappa=c`;
2. passes that actual `result` into `v62_export.zero_flow_tokens`, which raises
   if `result["T_v62"] != T0` or `zero_flow` is false;
3. passes the returned tokens through `extend_anchor_collisions`;
4. asserts the complete four-column SID equals Phase 1 by `array_equal`.

A reversed control perturbs `T_v62` outside the anchor and requires
`zero_flow_tokens` to raise, so a broken target-to-token connection cannot
silently pass.

`test_zero_flow_full_sid_reproduces_phase1` now also builds a zero-flow target
from the real Phase-1 tokens and carries it through the four-code export.

## Verification

- Candidate tests: **97 passed**.
- Stage2 identity tests: **18 passed**.
- `test_v62_freeze.py`: 10 passed.
- No Stage2/SID/Stage3/Stage4 training or evaluation.
- No mechanism formula, `model/*.py`, target `.npz`, 80% constant, or Stage3
  change.

## Receipts

- `results/research/issue1169/pytest_v62_all.log`
- `results/research/issue1169/pytest_identity.log`
- `results/research/issue1169/MODULE_CHECKS.json`
- `results/research/issue1169/source_hashes.txt`
- `results/research/issue1168/STATUS.json` now separates the 38-file #1167
  receipt from the 22-file #1168 receipt.
