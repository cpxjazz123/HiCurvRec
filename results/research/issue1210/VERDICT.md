# Issue #1210 verdict

## Acceptance checklist

| Item | Issue requirement | Actual | Evidence | Verdict |
|---|---|---|---|---|
| Prompt entry updated | Find real prompt/scheduler entry and update actual prompt | `.omp/motifgraphsid-iteration-prompt.md` updated; extension reads dynamically on every prompt build | `PROMPT_UPDATE.json`, `prompt_before.md`, `.omp/extensions/motifgraphsid-iteration.ts` | PASS |
| TIGER-only no supervision | Unsupervised original TIGER on 2018 Instruments only | Candidate copy of `TIGER_2018_base_rq`; config JSON byte-identical; no graph/motif/hyperbolic imports; no Stage4 T5 launched | `CONTRACT.md`, candidate tests, `RUN_LOG.md` | PASS |
| Genuine RQ-VAE training + export | 1000 epochs, 4-card DDP, 3×256, dynamic-vocab SID export from checkpoint | Run `stage2_743726368eee4d12ae8b91ad04f1c965`, world_size 4, epochs 1000, exported complete 9922-row SID | `completion_receipt.json`, `final_item_sids.json`, `CANDIDATE_DIAGNOSIS.json` | PASS |
| Overall collapse < 0.4 | Official three-code collapse strictly < 0.4 | `0.06924007256601494 < 0.4` | `gate_receipt.json`, `GATE_COMPARISON.json` | PASS |
| Per-layer usage >=128 | L1/L2/L3 each >=128/256 | `256/256`, `256/256`, `256/256` (utilization 1.0/1.0/1.0) | `gate_receipt.json`, `CANDIDATE_DIAGNOSIS.json` | PASS |
| Public gate passes | Real `issue1209.v1` gate receipt, no threshold/gate tampering | `final_status=PASS`, `allow=true`, exit 0; verified by `verify_gate_receipt` | `gate_receipt.json`, `gate_verify.log` | PASS |
| Implementation/reconstruction quality | No fake assignment/remap/hash buckets; monitor degradation | No SID remapping; revival uses current training residuals only; final recon MSE `0.00010084` vs baseline `0.00010668` (improved); final loss finite | `CANDIDATE_DIAGNOSIS.json`, `BASELINE_DIAGNOSIS.json`, unit tests 3 passed | PASS |
| No Stage4 T5 | Do not start Stage4/T5; stop after first accepted candidate | Only Stage3 RQ-VAE MCP launch executed; no T5 launch; loop is stopped after acceptance | `RUN_LOG.md`, MCP status history | PASS |
| Preserve failed/history | Baseline/results preserved; no overwrite/delete | Frozen baseline untouched; audit and candidate artifacts retained under new arm/run | `RUN_LOG.md`, `BASELINE_DIAGNOSIS.json` | PASS |

## Diagnostics / warnings note

The new gate reports `quant_error=0.030933` (below old diagnostic band low `0.035`) and `effective_rank=9.983` (above old diagnostic limit `8.0`). These are **diagnostic warnings only** (`issue1209.v1`); the frozen baseline already reports the same class of warnings (`quant_error=0.028009`, `effective_rank=8.574`). Candidate final training recon MSE improved (0.00010668 → 0.00010084), all layers are occupied, and no implementation degradation was observed. The entropy/max-bucket distribution improved or stayed comparable: L1 entropy 6.4608 → 7.7338 bits, max bucket 348 → 142; L2 entropy 6.9962 → 7.2943, max bucket 273 → 278; L3 entropy 7.9583 → 7.9504, max bucket 91 → 110.

## Root cause result

H1210-1 **RESOLVED**: periodic dead-code revival eliminated dead code lock-in; no scheduled revival from epoch 210 through 1000 found any dead code in any layer. H1210-0 **REFUTED** (revived codes remained occupied through genuine training without reconstruction degradation); H1210-2 **REFUTED** (no objective/gradient change was needed; the frozen VQ objective and assignment rule were retained).

## Closing checks

1. Production mechanism implemented: YES (`model/model.py::revive_dead_codes`, trainer integration).
2. Required tests actually run: YES (candidate tests 3 passed; prompt test 3 passed; pre-push gate 34+3 passed).
3. Required training completed: YES (run `stage2_743726368eee4d12ae8b91ad04f1c965`, exit 0, 1000 epochs, gate PASS).
4. Infra boundary respected: YES (`INFRA_BEFORE.sha256` == `INFRA_AFTER.sha256`, 50 public files unchanged; only prompt/candidate/evidence changed as explicitly required).
5. Any executable task remains: NO for issue #1210 acceptance; Stage4 recommendation verification is explicitly deferred by issue text.

No regret: candidate is the first accepted candidate; failed candidate history is empty, baseline retained.
