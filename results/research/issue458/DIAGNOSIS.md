# Issue #458 diagnosis

## Observed phenomenon

At epoch 1000 the training loop evaluates `get_indices` while the first-level
triangle bias is still active. It stores `final_collision` / `final_raw_unique`
from that biased assignment. After the loop, `clear_assignment_bias()` is called
and the SID is exported from the unbiased assignment. The same summary/checkpoint
receipt therefore mixes biased statistics with an unbiased SID.

## Competing hypotheses

| ID | Hypothesis | Status | Evidence |
|---|---|---|---|
| H1 | The export path itself is biased | REFUTED | `clear_assignment_bias()` precedes the export `get_indices`; zero-eta and biased-vs-cleared tests show distinct states |
| H2 | This is only a cosmetic record mismatch | REFUTED | `collision` is a SID-quality gate input; it can differ from the exported SID |
| H3 | The biased evaluation values were being reused as export values | RESOLVED | code inspection and `test_nonzero_bias_changes_tokens_and_clear_restores_export_view` |
| H4 | A separate `biased_*` namespace plus a post-clear consistency assertion is sufficient | RESOLVED | `export_statistics`, `assert_export_consistency`, `biased_diagnostics`; 47 tests pass |

## Root cause

The epoch-end evaluation and the export are two different quantization states,
but three aggregate fields were shared across them. The fix computes export
statistics from the unbias-cleared tokens, asserts them before any checkpoint or
SID write, and keeps epoch-end values only under `biased_*` keys.

## Evidence

- Before: code at `ff4b8779` showed `final_collision`/`final_raw_unique` assigned
  in the biased eval branch, then reused after `clear_assignment_bias()`.
- After: `train_rqvae.py` computes `export_statistics(raw_tokens)` after the
  clear, calls `assert_export_consistency` before `torch.save`, `np.save`, and
  `train_end`, and uses `biased_diagnostics` for the other namespace.
- Tests: 47 passed; DDP smoke exit 0.
