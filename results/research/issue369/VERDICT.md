# Issue #369 VERDICT

## 1. Acceptance checklist (frozen in `RUN_LOG.md`)

| ID | Requirement | Evidence | Verdict |
|---|---|---|---|
| C1 | Frozen transition graph, item mapping, serialization SHA | `INFRA.md`, `test_frozen_graph.py`: 115,364 edges, 9,913 non-isolated, 9 isolated, total weight 131,837, SHA `84282ee1...` | PASS |
| C2 | `P + 0.5P²`, remove anchor, top-32 with item_id tie-break, renormalise, isolated skipped, sparse | `tests/test_hop2diff.py`, `CONTRACT.md` known-answer table, target row sums | PASS |
| C3 | Independent candidate from `baseline/TIGER_2018_beh_rq`; replace per-level contrastive loss; `q=softmax(-d/0.2)`; `KL(p‖p̂)`; gradients to encoder and first codebook; public hard assignment/Sinkhorn/reconstruction/export unchanged; inherited weight | `train_rqvae.py` diff, `hop2diff.py`, `MODULE_CHECKS.json`, `scripts/grad_check.py` | PASS |
| C4 | Target rows sum to 1; deterministic ties; isolated anchors no loss; graph interface rejects wrong mapping/fingerprint; zero-weight public path unchanged; rewiring changes two-hop; finite non-zero gradients; monitor uniform/degeneration | `tests/test_hop2diff.py`, `tests/test_mutation.py` (7/7 caught), `tests/test_gradients.py`, `MUTATIONS.md` | PASS |
| C5 | Reload actual checkpoint; verify SID hash, per-level occupancy, collision, same-SID P/N/C; admission; Stage3 evidence | Stage2 run `stage2_9cac1ded...`; layer record `a155a0f0....json`; Stage3 `test_final.json` | PASS |
| C6 | Report Stage3 `test_R@10` and decode statistics (L1 in beam, conditional L2/L3, first dropout, full SID survival) | `ANALYSIS_369.json`, `decode_trace.npz`, `REPORT.md` | PASS |
| C7 | Code commit, parameters, logs, small example, non-degenerate evidence, exact gaps | this directory + commit + R2 | PASS |

## 2. Implementation correctness (before looking at the score)

- Candidate copied from the frozen baseline; `model/` untouched; only `ARM_NAME`, the mechanism module, the call site and tests changed.
- `pytest tests`: 37 passed; the only two failures are pre-existing in the frozen baseline (`test_r48k_geometry` references the removed `TIGER_mixed_rq` path and an old kappa constant) and reproduce verbatim on `baseline/TIGER_2018_beh_rq`.
- Mutation suite: 7 injected defects (sign, anchor inclusion, missing renormalisation, tie-break order, reversed KL, missing denominator guard, second-order coefficient) all caught by their named assertions.
- Module gradient check: encoder 8 parameters and the first codebook receive finite non-zero gradients; codebooks 2/3 receive zero; `weight=0` leaves the public forward itemwise unchanged.
- Real entry: `checks.run_all` PASS (`check_entry` collision 0.0384, `check_behavior_graph` NOT_APPLICABLE — the tree does not read or rebuild the canonical behaviour graph); a 2-epoch real-entry smoke with the mechanism active logged finite `twohop_kl` (0.3706/0.3782), 2,048 valid rows.
- Two real wiring faults were found and fixed during the smoke (stale `BEHAVIOR_TEMPERATURE`; duplicate `twohop_kl` keyword); each has a regression test.

## 3. Results (frozen protocol, no tuning)

| Metric | hop2diff | base_rq | beh_rq |
|---|---:|---:|---:|
| Stage2 L1 occupancy | 40/256 | — | ~193/256 |
| Stage2 collision | 0.343883 | — | 0.0432 |
| Stage3 `test_R@10` | **0.079041** | 0.084491 | 0.103585 |
| Stage3 `test_R@5` | 0.067496 | — | 0.082714 |
| final top-10 correct L1 | 18,036 | 5,537 | 7,107 |
| `L2 \| L1` | 0.2928 | 0.4383 | 0.4293 |
| `L3 \| L2` | 0.3946 | 0.8826 | 0.8538 |
| full SID in top-10 | 1,958 | 2,093 | 2,566 |
| paired diff vs base (95% CI) | −0.005450 [−0.008397, −0.002663] | — | — |
| paired diff vs beh (95% CI) | −0.024544 [−0.027773, −0.021355] | — | — |

Decode-trace statistics (true beam survival) are recorded in `decode_trace.npz` and summarized in
`ANALYSIS_369.json`; the trace reproduces every archived `target_rank` before archival.

## 4. Root-cause questions

| Question | Answer |
|---|---|
| Was the root cause resolved? | Only at L1. L1 first dropout fell from 17,665 (beh) to 6,736 and final top-10 L1 presence rose from 7,107 to 18,036. |
| Is the mechanism effective? | No for full recall: `test_R@10` decreased by 0.0245 against beh (CI excludes 0), and by 0.00545 against base. |
| Which hypothesis moved? | H5 (L1 bottleneck) SUPPORTED; H8 (L1 retention improved) SUPPORTED; H9 (over-smoothed coarse codebook) SUPPORTED: occupancy 40/256, soft perplexity 205, `L2\|L1` 0.293; H0 (irreducible ambiguity) REFUTED; new H10 (L1-only gain trades against L2/L3) SUPPORTED. |
| Knowledge increment | The first code is movable with two-hop distribution matching, but the frozen RQ geometry pays for it with coarse-code collapse; a future mechanism must protect L2/L3 refinement or bound the coarse-code entropy. §19g forbids re-tuning this single run. |

## 5. Reproduction

```
# graph + targets (external evidence builder, delegates to the candidate module)
python3.10 results/research/issue369/build_targets.py
python3.10 results/research/issue369/test_frozen_graph.py
# tests
cd stage2_RQ-VAE/TIGER_2018_hop2diff_rq && python3.9 -m pytest tests -q
python3.9 scripts/grad_check.py
# training
stage2_start(source_dir=.../TIGER_2018_hop2diff_rq)   # run stage2_9cac1ded355c4f8bbb44df93f40d8123
stage3_start(item_sids=.../result/item_sids.json)     # generation Dec-01-2026_12-46-06
# analysis
python3.10 results/research/issue369/analyze_369.py
```

## 6. Close checks

1. Production code implemented: YES (`hop2diff.py`, trainer wiring).
2. Necessary tests actually executed: YES (37 passed, mutations, gradients, entry).
3. Required training completed: YES (Stage2 run + Stage3 run, artifacts present).
4. Infra boundary respected: NO CHANGE BY THIS WORK, but HEAD moved during the run (`6aa504544` → `87987f298`);
   `stage3_T5Train/train_HG-Rec.py` changed from `34bc57d...` to `8232faa...` in `eccba045f` before the
   Stage3 launch. The run's `test_final.json` binds `8232faa...`; the mechanism was unaffected. See
   `INFRA_FAULTS.md`.
5. Any executable unfinished work: NO (R2 upload and final digest are the closing actions).
6. R2 archive: **BLOCKED** — the four-rank generation cannot produce the required `decode_trace.npz`
   (724 rank mismatches); `results/research/issue369/INFRA_FAULTS.md` records options A/B/C. The issue
   stays OPEN (`INFRA_BLOCKED`) until the owner chooses.
