# Issue #369 VERDICT

## Acceptance checklist

| ID | Requirement | Evidence | Verdict |
|---|---|---|---|
| C1 | Frozen transition graph, item mapping, serialization SHA | `INFRA.md`, `test_frozen_graph.py`: 115,364 edges, 9,913 non-isolated, SHA `84282ee1...` | PASS |
| C2 | `P+0.5P²`, remove anchor, top-32 tie-break, renormalise, isolated skipped, sparse | `CONTRACT.md` hand table, `tests/test_hop2diff.py`, target row sums | PASS |
| C3 | Independent candidate; replace per-level contrastive loss; `q=softmax(-d/0.2)`; `KL(p‖p̂)`; gradients to encoder + first codebook; public hard assignment/Sinkhorn/reconstruction/export unchanged | `train_rqvae.py`, `hop2diff.py`, `MODULE_CHECKS.json`, `scripts/grad_check.py` | PASS |
| C4 | Target rows sum to 1; deterministic ties; isolated anchors no loss; graph interface rejects wrong mapping/fingerprint; zero-weight no-op; finite non-zero gradients; monitor degeneration | `tests/test_hop2diff.py`, `tests/test_isolated_anchor.py`, `tests/test_mutation.py` (7/7), `MUTATIONS.md` | PASS |
| C5 | Reload actual checkpoint; verify SID hash, occupancy, collision, P/N/C; admission; Stage3 | Stage2 `stage2_622...`, SID `8f66adfa...`, layer record `8f66adfa....json`, Stage3 `test_final.json` | PASS |
| C6 | Report `test_R@10` and decode statistics | `ANALYSIS_369.json`, `decode_trace.npz` (0 rank mismatches), `REPORT.md` | PASS |
| C7 | Code commit, parameters, logs, small example, non-degenerate evidence, exact gaps | this directory + commit + R2 159 | PASS |

## Implementation correctness

- Candidate copied from the frozen baseline; the mechanism and its tests are the only research changes.
- `pytest tests`: 40 passed; the only two failures are pre-existing in the frozen baseline (`test_r48k_geometry` references the removed `TIGER_mixed_rq` path and an old kappa constant).
- Mutation suite: 7 injected defects caught by their named assertions.
- Module gradient check: encoder and first codebook receive finite non-zero gradients; codebooks 2/3 receive zero.
- Real entry/admission PASS; a 2-epoch mechanism-active smoke produced finite KL and 2,048 valid rows.
- Infra fixes verified: `test_infra_fix.py` (5 tests: checkpoint identity, infer batch, layout probe), Stage2
  `test_launch_layout.py` (4 tests), in-test trace 0 mismatches on 24,772 rows.

## Results (frozen protocol, no tuning)

| Metric | hop2diff | base_rq | beh_rq |
|---|---:|---:|---:|
| Stage2 L1 occupancy | 23/256 | — | ~193/256 |
| Stage2 collision | 0.387321 | — | 0.0432 |
| Stage3 `test_R@10` | **0.079525** | 0.084491 | 0.103585 |
| Stage3 `test_R@5` | 0.068545 | — | 0.082714 |
| final top-10 correct L1 | 15,241 | 5,537 | 7,107 |
| `L2 \| L1` | 0.3277 | 0.4383 | 0.4293 |
| `L3 \| L2` | 0.4392 | 0.8826 | 0.8538 |
| full SID in top-10 | 1,970 | 2,093 | 2,566 |
| paired diff vs base (95% CI) | −0.004965 [−0.007912, −0.002098] | — | — |
| paired diff vs beh (95% CI) | −0.024059 [−0.027047, −0.020951] | — | — |

Trace: L1 first loss only 4 rows; L2 first loss 13,789; L3 first loss 7,856; final-item loss 850; survived all 2,273.

## Root-cause questions

| Question | Answer |
|---|---|
| Was the root cause resolved? | At L1 yes: final top-10 L1 presence 15,241 vs 5,537/7,107, beam L1 loss 4 rows. |
| Is the mechanism effective? | No for full recall: `R@10` decreased by 0.0241 vs beh and 0.0050 vs base (CIs exclude 0). |
| Which hypotheses moved? | H5/H8 SUPPORTED; H9 SUPPORTED (occupancy 23/256, `L2\|L1` 0.328); H0 REFUTED; H10 (L1-only gains trade against L2/L3) SUPPORTED. |
| Knowledge increment | Two-hop coarse-code supervision can move L1 almost perfectly, but without protecting L2/L3 the coarse codebook collapses and full recall falls. §19g forbids re-tuning this single run. |

## Close checks

1. Production code implemented: YES (`hop2diff.py`, trainer wiring, infra fixes).
2. Necessary tests executed: YES (40 candidate tests, 5 infra, 4 Stage2 layout, 7 mutations, gradients, entry).
3. Required training completed: YES (Stage2 `stage2_622...`, Stage3 generation `Dec-01-2026_14-02-05`).
4. Infra boundary: changes were owner-authorized under option A/BUILD: Stage3 checkpoint consistency, in-test
   trace, per-mode warm daemons, Stage2/Stage3 layout probes, deterministic KMeans; drift recorded in
   `binding_drift.json`. No frozen baseline was modified.
5. Unfinished work: NO.
6. R2 archive: **159**, five pieces complete (source, SID, checkpoint, recall, decode trace), recorded in
   `results/research/issue139/r2_ledger.json`.

Result: COMPLETED with a valid negative scientific result.
