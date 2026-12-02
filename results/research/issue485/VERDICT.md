# Issue #485 verdict — `graphsq`: 4-ring square clustering on the L2 residual hard code

Single formal run, single seed, no retrain of any reference, no ablation (CLAUDE.md §19g).
All numbers below are recomputed from this run's own bytes on the same 24,772 test rows.

| identity | value |
|---|---|
| Stage2 immutable run | `stage2_issue485_r1` at `results/stage2_RQ-VAE/_runs/stage2_issue485_r1/TIGER_2018_graphsq_rq/` |
| SID | `.../result/item_sids.json`, sha256 `5c22f22a4976bc981a22ca96aa61f53c27567861c5522f547378bbac82dba7dd` |
| checkpoint (archived bytes) | `.../result/rqvae_best.pth`, sha256 `bbc9139dd0bcfe4f2c03a5036be2b2d60fb4c8d34282546b978110cddfb578a3` |
| checkpoint state dict | sha256 `3e77e28a48da2801cc7845329a3ae5415a1c9f39c5f10d9e2eb7b13c59f9e8eb` (identical to the audited state dict) |
| Stage3 run | `results/stage3_T5Train/TIGER_2018_graphsq_rq/logs/Amazon_2018_Instruments/Dec-02-2026_18-55-00` |
| test_final.json | sha256 `6d3caec420e9006c2959a4fe2a1eb9670d6fabadc98b5c0dfea9db6abc525fc4` |
| Stage4 audit | `results/research/issue485/stage4_audit.json` -> `verdict=PASS`, `archive_ready=true`, `issues=[]` |
| R2 archive | `r2:genrec/195/` (six pieces, ledger key `TIGER_2018_graphsq_rq/5c22f22a4976`) |

## 1. Requirement-by-requirement

| # | issue requirement | actual | evidence | verdict |
|---|---|---|---|---|
| 1 | file-for-file copy of `baseline/TIGER_2018_graphcoord_rq`, baseline SHA + per-file SHA + mechanism diff | 18 candidate / 13 baseline files hashed; changed `graphcoord.py`, `model/layers.py`, `model/model.py`, `train_rqvae.py`; added `graphsq.py`, `graphsq_reference.py`, `scripts/ddp_smoke.py`, `tests/test_graphsq.py` | `PROVENANCE.json` | PASS |
| 1 | `graphsq_stats.json` + frozen-graph isolation + 40 masked nodes + C4/C5 control + correlation gate | 9,922 nodes / 115,364 edges; valid 9,882, masked 40 (9 isolated + 31 degree-1); non-zero C4 9,755; total four-cycles 28,566,452; Pearson `0.018968`, Spearman `0.040698` (both `<0.05`) | `graphsq_stats.json`, `tests/test_graphsq.py` | PASS |
| 1 | gradient routing: encoder / `sq_head` / `vq_layers[1]` nonzero, L1/L3 codebooks + decoder + GraphCoord head exactly zero | asserted in the dedicated test | `tests/test_graphsq.py::test_l2_dual_forward_and_gradient_routes` | PASS |
| 1 | zero-weight equivalence to the baseline four-tuple path | asserted | `test_zero_weight_ramp_is_off_through_epoch_500` | PASS |
| 1 | checkpoint-reload audit (`sq_audit_loss`, `sq_audit_swap_delta`) | reload reproduces the saved audit; `audit_loss=0.0362522`, `audit_swap_delta=6.9201e-05` | `sq_head.json`, `tests/test_graphsq.py::test_checkpoint_reload_reproduces_the_l2_audit` | PASS |
| 1 | real `world_size=4` DDP smoke | `DDP_OK world=4 loss=1.62283814 sq=0.03600852`, exit 0 | `ddp_smoke_r1.log` | PASS |
| 1 | dedicated tests executed with persisted log | `37 passed in 6.73s`, exit 0 | `tests_r1.log` | PASS |
| 2 | 4 GPUs, 1 rank/card, 1024/rank, accum 1, global 4096, 1000 epochs, seed 42, KMeans `random_state=42` | all four rank banners show `world_size=4`, `global_batch=4096`, `epochs=1000`; wall `50.269 s` | `result/logs/train_migrated.log`, `training_metrics.jsonl` | PASS |
| 2 | four-rank logs + real batch/world evidence | per-rank `device=cuda:0..3` / `world_size=4` / `global_batch=4096` banners | same log | PASS |
| 2 | sq activation trajectory around epoch 500 | `w=0, sq=0` through 500; 501 `2e-05/0.398651`; 750 `0.005/0.103295`; 1000 `0.01/0.035830` | `training_metrics.jsonl` | PASS |
| 2 | exported SID + SHA + three-level collision + occupancy + P/N/C + `l1_hard_er` + audits + per-item change vs R2 163 | SID `5c22f22a…`; collision `0.327353`; occupancy `72/249/256`, max buckets `5217/486/69`; `l1_positive_hit_rate=0.581786`, `l1_negative_hit_probability=0.434351`, `l1_hard_er=1.339436`; `sq_audit_loss=0.0362522`, `sq_audit_swap_delta=6.9201e-05`; change L1 `0.996271`, L1+L2 `1.0`, L1+L2+L3 `1.0` | `stage2_metrics/5c22…json` | PASS |
| 3 | run the existing SID gate, no bypass | `allow=true`, collision `0.3274 < 0.40`, quant `0.0877`, effective rank `1.0034` | `stage3_start.log` -> `sid_quality` | PASS |
| 4 | T5 same architecture, 4 GPUs, 150 epochs, seed 42, beam 20, same-run trace | `stage3_completed_epochs=150`, `stage3_world_size=4`, frozen protocol check `ok=true`; `decode_trace.npz`, `decode_trace_manifest.json`, `predictions/`, `decode_trace_table.csv` + `meta.json` all written by the test phase itself | `test_final.json`, `stage3_input_config`, trace identity `rank_mismatches=0` | PASS (protocol), negative metric |
| 5 | Stage4 audit PASS / `archive_ready=true` / `issues=[]` | exactly that | `stage4_audit.json` | PASS |
| 6 | single-run report on the same 24,772 rows | sections 2–4 below | `stage3_analysis.json`, `replay_r1.log` | PASS |

## 2. Paired result (same 24,772 rows, same-run traces)

| comparison | hits | Recall@10 | Δ hits | Δ pp | candidate-only / reference-only |
|---|---:|---:|---:|---:|---:|
| candidate | 2,099 | `0.08473276279670595` | — | — | — |
| vs R2 163 (`graphcoord`, `0.10293880187308252`) | 2,550 | `0.10293880187308252` | **−451** | **−1.8206** | 326 / 777 |
| vs R2 123 (`beh_rq`, gate, `0.1035846923946391`) | 2,566 | `0.1035846923946391` | **−467** | **−1.8852** | 501 / 968 |

First-failure decomposition and conditional survival:

| level | candidate | R2 163 | R2 123 |
|---|---:|---:|---:|
| L1 first failures | 195 | 12,318 | 12,117 |
| L2 first failures | **11,341** | **8,108** | 8,353 |
| L3 first failures | 9,873 | 1,038 | 995 |
| full-SID first failures | 1,264 | 758 | 741 |
| conditional `L2\|L1` | 0.538552 | 0.348964 | 0.339945 |
| conditional `L3\|L2` | **0.254080** | **0.761160** | 0.768712 |
| conditional `full\|L3` | 0.375855 | 0.229141 | 0.224070 |
| zero-hit share L1 / L2 / L3 / full SID | 0.007872 / 0.465687 / 0.864242 / 0.915267 | 0.497255 / 0.824560 / 0.866462 / 0.897061 | 0.489141 / 0.826336 / 0.866503 / 0.896415 |
| L1 mean rank / median / `<20` share | 0.9907 / 0 / 0.99213 | — | — |
| `er = p_share_pos / p_share_neg` (`l1_hard_er`) | 1.339436 | not recomputed here | not recomputed here |

Reading: the candidate has almost no L1 first failures — because the L1 book collapsed to 72 of 256
codes (max bucket 5,217). That superficially improves `L2|L1` while the **absolute** L2 first-failure
count rises by 3,233 rows and the conditional `L3|L2` survival falls from 0.761 to 0.254. The
SID carries less joint information in total (L3 collision `0.327353` vs `0.036686` for R2 163).

## 3. Mechanism intermediates

| quantity | candidate | reference |
|---|---:|---:|
| L2 within-code variance of `y_sq` (mean over codes with ≥2 valid items) | **0.051020** (235 codes) | R2 163: **0.667103** (256 codes) |
| total variance of `y_sq` over valid items | 0.938737 | 0.938737 |
| share of `y_sq` variance explained by the L2 code | **0.94565** | 0.28936 |
| `sq_audit_loss` (Huber, train items 9,871 valid rows) | 0.0362522 | — |
| `sq_audit_swap_delta` (one-row target +1.0 perturbation) | 6.9201e-05 | — |

`y_sq` quantile groups over test target items (condition on the target item's structural role):

| group | rows | L1 survival | L2 survival (unconditional) | Recall@10 |
|---|---:|---:|---:|---:|
| low | 8,210 | 0.999878 | 0.366748 | 0.076736 |
| mid | 8,261 | 0.977485 | 0.412783 | 0.072025 |
| high | 8,158 | 0.999755 | 0.829615 | 0.107134 |

The readout did what it was designed to do at L2: it compressed the structural target into the L2
code identity (28.9% → 94.6% between-code variance). It did **not** produce the predicted ordering
benefit: L2 first failures rose, and the final recall is 1.82 pp below R2 163.

## 4. Root cause and knowledge increment

The issue's diagnosis is H6: supervising the L2 residual hard code with `C4` should improve L2
first-failure survival and R@10. **REFUTED** on this run.

What was learned (all measured, none inferred from a second seed):

1. The L2 readout is strong enough to reorganize L2 assignment: the between-code share of
   `y_sq` variance rises from 0.289 (frozen GraphCoord SID) to 0.946. The mechanism therefore
   did reach the L2 hard code, not only the encoder representation.
2. Structural alignment of L2 is not sufficient: the same run loses 3,233 additional L2 first
   failures and 8,835 L3 first failures relative to R2 163.
3. The run's L1 Sinkhorn assignment collapsed after the term activated (223 unique L1 codes at
   epoch 500 → 187 at 550 → 141 at 600 → 72 at 1000; the frozen GraphCoord run that matches the
   pre-activation trajectory ends at 250). Whether the collapse is *caused* by the sq gradient is
   **INCONCLUSIVE**: identical GraphCoord runs show wide L1 occupancy spread (104/90 at epoch 500
   ending at 125/110), so run-specific drift is a competing explanation, and §19g forbids an
   ablation that would separate them. The temporal coincidence and the 0.036-level
   `sq_loss` are recorded as evidence, not as a causal claim.
4. The `sq_audit_swap_delta` of 6.9e-05 is a one-row +1.0 target perturbation, not a codebook
   swap; it carries no information about code-identity sensitivity and should not be read as one.

## 5. Reconciliation (independent recomputation)

`tools/iteration/replay.py` on the Stage3 generation (log `replay_r1.log`) — every check PASS:

- SID chain: `distinct_l3_triples 6674`, `distinct_l2_prefixes 650`, `l3_collision 0.32735335617818984`,
  `l3_refinement_gain_bits 4.874086048201238` — recomputed equals stored at tolerance 0/1e-10.
- Independent reduction of `predictions/`: `test_recall@5 0.06729371871467786`,
  `test_recall@10 0.08473276279670595`, `test_ndcg@5 0.05733176259734734`,
  `test_ndcg@10 0.06293643843522033` — equal to `test_final.json` at 1e-10.
- Artefact identities: `test_final`, SID, Stage2 checkpoint, export manifest, archive binding all
  match their recorded sha256.
- `sq_audit_loss` independently rebuilt from `item_sids.json` + `rqvae_best.pth` +
  `sq_head.pth` + the frozen target over the 9,871 audited rows: `0.0362360` (float64) versus the
  recorded float32 `0.0362522`, difference `1.6e-05` — within the declared 1e-4 tolerance.
- The archived checkpoint bytes differ from the bytes present when `sq_head.json` was written
  (`bbc9139d…` vs `0fda5feb…`) because the export step re-serialized the same weights with
  provenance; the state-dict hashes are identical (`3e77e28a…`), so the audit is bound to the
  archived weights.
- The decode trace reports `rank_mismatches=0` and the archived `target_rank`, i.e. the trace is
  the test-time beam history, not a replay.
- Live tree versus executed snapshot: the immutable `_runs/.../src` copy is the executed code and
  is what R2 archived. The live `stage2_RQ-VAE/TIGER_2018_graphsq_rq/` differs only by the four
  literal target-identity constants added to `graphcoord.py` after the run (read by the archive
  checker, not by training) and one extra mutation test in `tests/test_graphsq.py`; every mechanism
  file (`graphsq.py`, `model/*`, `train_rqvae.py`) is byte-identical to the snapshot, so the
  37-test run exercises the executed mechanism.

## 6. Closing checks (skill §6.4)

1. Production code implemented: **yes** — real mechanism in the candidate trainer/model, not a stub;
   37 dedicated tests and the real entry pass.
2. Required tests executed: **yes** — `tests_r1.log` (37 passed, exit 0), `ddp_smoke_r1.log`
   (`DDP_OK world=4`, exit 0); no test was silently skipped.
3. Training completed: **yes** — four-rank 1000-epoch Stage2 and 150-epoch Stage3, with run ids,
   logs, checkpoint and metrics retained; Stage4 `PASS`.
4. Infra boundary: **yes** — `FROZEN`; the archive binding re-validated every recorded
   candidate/infrastructure source hash at upload time (`validate_binding` passed), no admission
   threshold, asset or `tools/iteration/` file was modified. The candidate's `_repo_root` tightening
   happened before the run and is recorded in `PROVENANCE.json`; it changes only which directory is
   accepted as the repository root.
5. Unfinished work: **none** for this issue. The negative result is a completed experiment, not a
   defect to be tuned away (§5 of the skill; §19g forbids parameter retuning, multi-seed reruns and
   ablations).

## 7. Archive

Six pieces uploaded to `r2:genrec/195/` and verified (`r2_upload.log`): mechanism source +
`stage2_source.tar.gz` + `archive_binding.json`, `item_sids.json`, `rqvae_best.pth`,
`recall.json` (24 keys), `decode_trace.npz`, `decode_trace_table.csv`. Ledger entry
`results/research/issue139/r2_ledger.json` key `TIGER_2018_graphsq_rq/5c22f22a4976`.
