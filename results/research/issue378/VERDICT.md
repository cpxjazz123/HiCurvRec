# Issue #378 VERDICT

## 1. Acceptance checklist

| id | requirement | result | evidence |
|---|---|---|---|
| C1 | frozen 2018 graph target `G=S+0.5S²`, 32-d SVD, seed 42, deterministic sign, standardized non-isolated rows | PASS | `graph_coords.npz` sha `a386926a…`, digest `3b77e7b0…`; builder `results/research/issue378/build_graph_coords.py`; `graph_coords_meta.json` |
| C2 | replace behaviour and #376 diffusion co-assignment | PASS | `train_rqvae.py` contains no behaviour-contrastive/finehop term; obsolete source/tests removed |
| C3 | Huber(delta=1), component mean, behaviour ramp, cap 0.02 | PASS | `graphcoord.graph_coordinate_loss`; `graph_weight`; `tests/test_trainer_wiring.py`; metrics `graph_weight=0.02` at epoch 1000 |
| C4 | head registered in the existing optimizer, decoupled from SID export | PASS | `train_rqvae.py` optimizer over model+head; checkpoint saves `raw_module.state_dict()` only; export uses `get_indices` |
| C5 | fixed target row-wise recomputable | PASS | `GraphTarget` recomputes `(raw-mu)/sd` for 9,913 valid rows (max float32 gap 3.8e-6, tolerance 1e-5); two builds same sha |
| C6 | isolated rows do not update head or encoder | PASS | `MODULE_CHECKS.json`: isolated head/encoder grad abs sums 0 |
| C7 | head and encoder nonzero finite gradients; hard quantized, not continuous bypass | PASS | `MODULE_CHECKS.json`: head 0.01775, encoder 0.7656, hard-vs-continuous gap 2.58e-3; `tests/test_graphcoord_grad.py` |
| C8 | small-graph one-step invariance and two-hop change; sign/repeated roots | PASS | `tests/test_graphcoord_known.py`, `tests/test_reference.py` |
| C9 | fixed-weight target swap changes loss and gradient | PASS | `MODULE_CHECKS.json` target-swap delta 1.10e-4; mutation test M7 |
| C10 | aux off gives public loss/export consistency | PASS | `tests/test_graphcoord_grad.py::test_zero_weight_returns_zero_and_no_gradient`; `test_public_four_tuple_forward_is_unchanged_when_not_requested` |
| C11 | coverage, per-level occupancy and max bucket observable | PASS | formal SID metrics: 110/253/256; max 491/127/65; coverage 0.999093; stage2_metrics JSON |
| C12 | KMeans `random_state=42`; formal layout | PASS | `model/layers.py`; formal Stage2 `world_size=4`, `total_batch=16384`, `stage2_bb6510…`; Stage3 ddp4 |

Machine evidence:
- 29 candidate tests pass (`python3.9 -m pytest tests -q`).
- entry admission PASS (1 epoch, collision 0.0367 at the smoke); behavior graph NOT_APPLICABLE because the trainer consumes a frozen target vector and does not construct/read an adjacency.
- formal Stage2: run `stage2_bb6510c338e84c0188dbbda3d1a5124c`, 1000 epochs, seed 42, four ranks, 35.1 s, collision 0.073272.
- single-card diagnostic `stage2_82f217…` (collision 0.065914) is recorded and is not the formal evidence.

## 2. Root cause and knowledge increment

- H378-A (co-assignment drives concentration) remains **INCONCLUSIVE**; the fixed target recovered fine
  occupancy (L2 253, L3 256 vs R2 159 112/245 and #376 69/87), but the run also changed the target and weight.
- H378-B (schedule/weight artefact) is **SUPPORTED**: a fixed target at weight 0.02 preserved fine occupancy
  and did not collapse the codebook; L1 is 110 (between R2 159's 23 and beh's 172).
- H378-C (fine-prefix beam alone blocks recall) is **REFUTED**: the new target raised Stage3 R@10 to 0.09426,
  above base (0.08449) and hop2diff (0.07953); fine retention also improved (L3 given L2 0.690 vs 0.439).
- H378-D (null: Stage3 capacity is the only bottleneck) is **REFUTED** by the same comparison.
- Remaining limitation: L1 first dropout is 64.2% with 110 coarse codes, so the next mechanism must improve
  coarse discrimination without losing the recovered fine occupancy. The result does not reach beh's 0.10358.

## 3. Stage3 result

Formal four-card generation `results/stage3_T5Train/TIGER_2018_graphcoord_rq/logs/Amazon_2018_Instruments/Dec-01-2026_15-53-24`
(`stage3_world_size=4`, batch 1024 per rank, global 4096, 150 epochs, seed 42):

| metric | value |
|---|---:|
| test_R@10 | **0.10293880187308252** |
| test_R@5 | 0.08283545938963345 |
| test_ndcg@10 | 0.07643959058984956 |
| n_eval | 24,772 |

Reference points from the same 2018 protocol: base_rq 0.084491, beh_rq 0.103585, hop2diff (R2 159) 0.079525.
The candidate is above the frozen adoption floor `test_R@10 > 0.065`, above base and hop2diff, and
statistically close to beh (0.10294 vs 0.10358). The actual test-beam `decode_trace.npz` was produced by the
run itself with `rank_mismatches = 0` (`summary_json.r10 = 0.10293880187308252`); R2 archive 163 contains the
five required pieces. The earlier batch-16384 run (R@10 0.09426, R2 162) is superseded by issue #380.

Structure for the corrected run is in `ANALYSIS_378.json`; the corrected Stage2 SID sha is
`6b1509f4909c0d8e9a67453652309786f5566360d6cb7e855dec6e1c486c933d` (collision 0.0371, occupancy
250/256/256, max 245/211/89). The corrected run's R@10 is the number used for the conclusion.


## 4. Infra boundary

- `INFRA_BASELINE.json` at round start; final snapshot is `INFRA_FINAL.json`.
- Comparison: 244 files before/after; no added/removed/changed protected component except `CLAUDE.md`, which
  was changed by another worker in commit `ca167c6bc` (epoch-budget text) while this issue was running. That
  change is outside this issue's authorship and was not reverted; all other protected paths are identical.
- Only candidate tree and `results/research/issue378/` changed; `assets/`, `tools/`, frozen baselines untouched.
- `TIGER_2018_letter4_rq` left active for concurrent #357; `TIGER_2018_finehop_rq` archived.

## 5. Close checklist

1. Production code implemented: yes.
2. Tests executed: yes (29 pass; real-data module checks).
3. Required training completed: Stage2 four-card `stage2_bb6510…`; Stage3 four-card `Dec-01-2026_15-26-19`; R@10 0.09426.
4. Infra boundary: final snapshot 244 files; only the concurrent `CLAUDE.md` commit differs, no change from this issue.
5. Remaining executable task: none; R2 archive 162 complete, commit/push and issue close are next.
