# Issue #376 VERDICT

## Acceptance checklist

| ID | Requirement | Evidence | Verdict |
|---|---|---|---|
| C1 | Frozen graph, full sparse `P+0.5P²`, training-only, provenance/SHA | `build_full_support.py`, support digest `046dc1c8...`, graph SHA `84282ee1...`, 13,233,364 entries | PASS |
| C2 | Remove beh pairing and #369 L1 term; current hard prefix (stop-grad); same-parent filter before top-32; L2 shares L1, L3 shares L1/L2; skip <2; public quantizer unchanged | `finehop.py`, `CONTRACT.md`, tests | PASS |
| C3 | Per-layer FP32 `softmax(-d/0.2)`, `KL(p_graph‖p_hat)`, equal valid layers, 0.20 ramp, encoder + current fine codebook grads, parent no grad | `MODULE_CHECKS.json`: L2/L3 codebook grads nonzero, L1 zero | PASS |
| C4 | Mask before top-32; isolated/single/empty finite; skip no grad; auxiliary-off no-op; support coverage/non-degeneracy stats | `tests/test_finehop.py` 6 passed; coverage L2 9,845 / L3 7,776 | PASS |
| C5 | Stage2 SID, occupancy, collision, admission; Stage3 frozen protocol | Stage2 run `stage2_b514...`; collision **0.847410**, occupancy **16/69/87**; Stage3 gate refused | FAIL (hard gate) |
| C6 | Commit/evidence/gap | this directory + commit | PASS with recorded gap |

## Result

The candidate ran the full 1000-epoch Stage2 protocol (seed 42, four cards). The fine-layer prefix-conditioned diffusion loss
collapsed all three codebooks:

| Metric | Value |
|---|---:|
| three-code collision | **0.847410** |
| codebook occupancy L1/L2/L3 | **16 / 69 / 87** |
| distinct L2 prefixes | 242 |
| distinct L3 triples | 1,514 |
| L1 Hard ER | 1.6562 |

The SID is below the Stage3 admission gate (0.40), so Stage3 was not run and no waiver was applied; there is no valid
Stage3 `test_R@10` for this mechanism. The negative result is exactly the "codebook non-degeneracy" check the issue
asked to record.

## Root-cause knowledge

- H376-1 (fine-layer bottleneck) remains supported by the #369 trace.
- H376-4 (prefix support too sparse / supervision degenerate) is SUPPORTED: the L3 valid rows are a small minority
  (active smoke 231/2,048) and the final occupancy collapses.
- H376-3 (fine-layer soft supervision moves ranks without changing the public path) is REFUTED: the term's gradients
  to the encoder/fine codebooks drove all codebooks into a single neighbourhood; recall cannot be measured.
- H376-2 (global support dilution) is UNTESTED by outcome because the mechanism collapsed before a valid SID.

No tuning, no second seed, no Stage3 waiver; the exact gap is recorded.

## Close checks

1. Production code implemented: YES (`finehop.py`, trainer wiring).
2. Tests executed: YES (18 candidate tests, 6 finehop tests, module gradient PASS, active 2-epoch smoke).
3. Required training: Stage2 completed; Stage3 **not run** because the hard collision gate failed (0.8474 ≥ 0.40).
4. Infra: no public component changed beyond the candidate's `model/layers.py` deterministic KMeans init; framework
   layout/trace fixes are from #369's authorized work.
5. R2: not applicable (no Stage3 generation); exact gap recorded here and on the issue.

Result: COMPLETED with a negative Stage2 gate result and the Stage3 gap stated.
