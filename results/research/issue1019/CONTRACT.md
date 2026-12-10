# Issue #1019 contract (Phase 3 second segment, single-card full runs)

Locked implementation: `1a0142e033` (do not modify mechanism code, hyperparameters,
protocol or evaluation set).

Candidates and Phase 1 references:
| motif | candidate | Phase 1 | S_single |
|---|---|---|---|
| wedge | graphwedge_geokernel_phase3_sametarget_rq | 1,981 | 2,011 |
| m4 | graphm4_geokernel_phase3_sametarget_rq | 2,021 | 2,051 |
| m3 | graphm3_geokernel_phase3_sametarget_rq | 1,778 | 1,808 |
| recip | graphrecip_geokernel_phase3_sametarget_rq | 2,136 | 2,166 |
| ffl | graphffl_geokernel_phase3_sametarget_rq | 1,769 | 1,799 |

Acceptance:
1. Each candidate completes one Stage2 -> SID -> Stage3 -> test_final.json chain.
2. Determinism gate passes per run.
3. `PHASE3_RESULTS.json` has hits/R@10/layer_hits/SID/guard/test_final path.
4. Per-motif verdict vs Phase 1: positive if >= S_single, partial if
   Phase1 < fluid < S_single, negative if < Phase 1.
5. `model/*.py` zero diff; no mechanism/hyperparameter/protocol/eval change.
6. No repeat run, no multi-seed, no Stage4/R2, no replay.
7. Report states this is a same-target clean mechanism comparison.

Protocol: single card; Stage2 micro-batch 1024 x accum 4 = global 4096, 1000
epochs, seed 42; Stage3 per-rank 1024, 150 epochs, seed 42, beam 20;
`GENREC_COUNT_ONLY=1` (test_final only); no Stage4/R2.

INFRA_MODE: FROZEN. Only test-path plumbing is allowed; no mechanism changes.
